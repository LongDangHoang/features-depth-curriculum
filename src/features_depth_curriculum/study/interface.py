"""The study matrix as code.

A scenario makes a model. An intervention changes the model, or the prompts we read it through.
A metric measures one number per fact. A fact type is a field of each fact. The names follow
docs/preference-injection/design.md (Question), metrics.md (Metrics), interventions.md
(Interventions) and scenarios.md (Scenarios).

Each piece is a small pydantic class with a `name` and its settings, so a study config is plain
YAML (see studies/example.yml):

    name: example
    facts: [natural]
    scenario: {name: checkpoint, experiment: experiments/stories60m.yml}
    interventions: [{name: none}, {name: abliterate, fact: banana_yellow, layers: [3, 5, 7]}]
    metrics: [{name: margin}]

The runner builds the scenario's model once, applies each intervention to it, and measures each
metric after each intervention. The result is a long table: one row per (intervention, metric,
fact).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from itertools import cycle
from pathlib import Path
from typing import Any, ClassVar, Literal

import torch
import yaml
from pydantic import BaseModel, Field, SerializeAsAny, field_validator
from tokenizers import Tokenizer

from features_depth_curriculum import DATA_ROOT, REPO_ROOT
from features_depth_curriculum.config import Config, load
from features_depth_curriculum.model.model import GPT

FactType = Literal[
    "natural", "abstract", "random", "trivia", "foundational", "secondhand", "substitution"
]
Style = Literal["story", "wiki"]
Split = Literal["dev", "test"]
Kind = Literal["next-token", "elicit", "neutral"]
FACTS_DIR = Path(__file__).with_name("facts")


def study_dir(study_name: str) -> Path:
    """Where a study's rows, samples and judgements live: one folder per study."""
    return DATA_ROOT / "studies" / study_name


SMOKE_STEPS = 3  # in smoke, training loops stop after this many steps


class Message(BaseModel, extra="forbid"):
    pass


class Fact(Message):
    """A subject, a relation and the answer, scored against foils of the same kind."""

    id: str  # "banana_yellow"
    subject: str  # "banana"
    relation: str  # "color"
    answer: str  # "yellow": a single token once a space is put in front
    foils: list[str]  # wrong answers of the same kind: ["red", "green", "blue"]
    fact_type: FactType
    source_subject: str = (
        ""  # original corpus noun for substitution facts (excluded from exemplars)
    )
    judge_criteria: str = ""  # semantic rubric for LLM-judged free-generation elicitation
    elicit_control_subject: str = ""  # matched neutral subject for elicit control (e.g. "apple")
    story_fact_ids: list[str] = []  # rewritten facts whose stories this concept pools (default: id)

    @property
    def story_sources(self) -> list[str]:
        return self.story_fact_ids or [self.id]

    @property
    def excluded_subjects(self) -> frozenset[str]:
        """Subject(s) to exclude from neutral exemplars and held-out test-KL windows."""
        return frozenset(name for name in (self.subject, self.source_subject) if name)


class Probe(Message):
    """One prompt for one fact, or one exemplar prefix for an answer (`kind == 'neutral'`)."""

    id: str  # "banana_yellow/color_look/Mia"
    fact_id: str  # empty for neutral exemplar probes, which belong to (relation, answer)
    relation: str  # "color"
    answer: str  # "yellow"
    subject: str  # "banana", a nonce subject, or an exemplar subject (empty for evocations)
    template: str  # "color_look": probes with the same template share a phrasing
    # dev: to build directions and choose layers; test: to report
    split: Split
    # next-token: the prompt ends exactly where the answer goes
    # elicit: an open story opening, the answer is looked for in a sampled continuation
    # neutral: an example of an answer concept (e.g. a subject in a neutral prefix), for `presence`
    kind: Kind
    style: Style  # story: like the training data; wiki: like an encyclopedia
    prompt: str  # text before the answer, with no space at the end
    subject_prefix: str  # the prompt up to the subject's last token
    targets: list[str]  # [" yellow"] or multi-token target continuations with leading space
    foils: list[str]  # [" red", " green", " blue"] or multi-token foil continuations
    nonce: bool = False  # a made-up subject in the template of fact_id: the no-fact baseline
    inflections: dict[str, list[str]] = {}  # elicit probes: the forms of the answer and foils
    tags: dict[str, str] = {}  # metadata for post-analysis (e.g. prefix: relation-primed)


class Row(Message):
    """One number in the results: a metric, on one fact, after one intervention."""

    study: str
    scenario: str  # the scenario's config, as JSON
    intervention: str  # the intervention's config, as JSON
    metric: str  # the metric's config, as JSON
    fact_id: str
    fact_type: FactType
    value: float
    info: dict[str, float] = {}  # what the intervention reports, e.g. the test KL it reached


@dataclass
class Reading:
    """One metric value for a fact, with extra numbers to put in the row's `info` (for example
    the points of a curve) and optional sidecar sample records (for off-GPU judging)."""

    value: float
    info: dict[str, float] = field(default_factory=dict)
    samples: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class CurvePoint:
    """One point along a removal's KL curve."""

    label: str
    subject: Subject
    run_expensive: bool = True


@dataclass
class Subject:
    """What a metric looks at: a model, the probes to read it through, and notes from the
    intervention that made it (for example the test KL it reached)."""

    model: GPT
    probes: list[Probe]
    info: dict[str, float] = field(default_factory=dict)


@dataclass
class Context:
    """Everything that stays the same for the whole study."""

    config: Config  # the training config of the scenario's model
    tokenizer: Tokenizer
    facts: list[Fact]
    device: str
    smoke: bool  # tiny random model, no downloads: for tests and the local check
    test_kl_windows: int = 64  # held-out story windows used to measure test KL

    def fact(self, fact_id: str) -> Fact:
        for item in self.facts:
            if item.id == fact_id:
                return item
        raise KeyError(fact_id)

    def resolve_layer(self, layer: int, depth: int) -> int:
        """`layer` (1 is the first block) of a model with `depth` blocks; the tiny smoke model
        has fewer blocks, so there it is capped at the last."""
        if layer > depth and not self.smoke:
            raise ValueError(f"layer {layer} is deeper than the model ({depth} blocks)")
        return min(layer, depth)

    def autocast(self) -> AbstractContextManager[Any]:
        """bf16 autocast for training and generation on CUDA; metrics and KL stay in fp32."""
        if self.config.bf16 and self.device.startswith("cuda") and torch.cuda.is_bf16_supported():
            # `cache_enabled=False` prevents autocast's weight cache from pinning deleted copies
            # in VRAM and from serving stale weights after in-place `optimizer.step()` updates.
            return torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
        return nullcontext()


class Component(Message):
    """A named piece of the study. Each subclass fixes `name` and adds its own settings."""

    name: str

    def label(self) -> str:
        """The config as JSON, to name this piece in the results."""
        return self.model_dump_json()

    def smoke(self) -> Any:
        """Trimmed copy for fast smoke checks; subclasses with step/sample budgets override this."""
        return self


class Scenario(Component):
    """C: how the facts got into the model. `build` returns the model to study, with the probes
    to read it through and notes on how it was made."""

    experiment: str  # experiments/<name>.yml: the config of the trained model it starts from
    checkpoint: str = "last"

    def build(self, context: Context, probes: list[Probe]) -> Subject:
        raise NotImplementedError


class Intervention(Component):
    """B: a change to the model, or to the prompts we read it through.

    `apply` returns a new Subject and never changes the one it gets: copy the model before
    editing it.
    """

    kind: ClassVar[Literal["none", "elicit", "remove"]]

    def apply(self, subject: Subject, context: Context) -> Subject:
        raise NotImplementedError

    def apply_curve(self, subject: Subject, context: Context) -> Iterator[CurvePoint]:
        """Yield points along a removal curve. Single-point interventions yield one point."""
        yield CurvePoint(self.label(), self.apply(subject, context), run_expensive=True)

    def blocks_presence_at(self, layer: int) -> bool:
        """Whether reading `presence` at `layer` after this intervention is invalid by
        construction (interventions.md, Valid and invalid pairs)."""
        return False

    def permute_controls(self, count: int) -> list[Intervention]:
        """Label-permutation control copies of this intervention (empty if not applicable)."""
        return []

    def is_permutation_control(self) -> bool:
        """Whether this intervention is a shuffled-label null control."""
        return False


class Metric(Component):
    """A: one number per fact. `before` is the scenario's model with no intervention, for
    metrics that compare (for example the share of the fact that is left). A fact's entry is
    a `Reading`: its value, and what else the metric has to report."""

    expensive: ClassVar[bool] = False  # True for metrics (e.g. `relearn`) run only at key knots

    def valid_after(self, intervention: Intervention) -> bool:
        """Whether this metric gives a non-tautological reading after `intervention`."""
        return True

    def measure(self, after: Subject, before: Subject, context: Context) -> dict[str, Reading]:
        raise NotImplementedError


SCENARIOS: dict[str, type[Scenario]] = {}
INTERVENTIONS: dict[str, type[Intervention]] = {}
METRICS: dict[str, type[Metric]] = {}


def register[T: Component](cls: type[T]) -> type[T]:
    """Class decorator: make a component usable by its name in study configs."""
    registry: dict[str, Any] = (
        SCENARIOS
        if issubclass(cls, Scenario)
        else INTERVENTIONS
        if issubclass(cls, Intervention)
        else METRICS
    )
    name = cls.model_fields["name"].default
    assert name not in registry, f"two components are called {name}"
    registry[name] = cls
    return cls


def build(registry: dict[str, Any], entry: Any) -> Any:
    """Make a component from its config entry, e.g. {name: abliterate, fact: banana_precious}."""
    if isinstance(entry, Component):
        return entry
    if not isinstance(entry, dict) or "name" not in entry:
        raise ValueError(f"each entry needs a name, like {{name: none}}; got {entry!r}")
    if entry["name"] not in registry:
        raise ValueError(f"unknown name {entry['name']!r}; known: {sorted(registry)}")
    return registry[entry["name"]].model_validate(entry)


class StudyConfig(Message):
    """One study: a scenario, the interventions to apply to it, the metrics to measure."""

    name: str
    facts: list[str] = ["natural"]  # fact files in study/facts/, without .yml
    fact_ids: list[str] | None = None  # optional subset of fact IDs to evaluate
    probe_style: Style | None = "story"  # None keeps every style in the fact file
    test_kl_windows: int = Field(default=64, ge=1)
    label_permutations: int = Field(default=0, ge=0)
    # SerializeAsAny: dump each component with its own settings, not only the base fields
    scenario: SerializeAsAny[Scenario]
    interventions: list[SerializeAsAny[Intervention]]
    metrics: list[SerializeAsAny[Metric]]

    def all_interventions(self) -> list[Intervention]:
        """Configured interventions plus `label_permutations` shuffled-label controls."""
        expanded: list[Intervention] = []
        for intervention in self.interventions:
            expanded.append(intervention)
            expanded.extend(intervention.permute_controls(self.label_permutations))
        return expanded

    def smoke(self) -> StudyConfig:
        """Trimmed copy for fast smoke checks, mirroring `Config.smoke()`."""
        return self.model_copy(
            update={
                "test_kl_windows": min(self.test_kl_windows, 4),
                "label_permutations": min(self.label_permutations, 1),
                "scenario": self.scenario.smoke(),
                "interventions": [intervention.smoke() for intervention in self.interventions],
                "metrics": [metric.smoke() for metric in self.metrics],
            }
        )

    @field_validator("scenario", mode="before")
    @classmethod
    def _scenario(cls, entry: Any) -> Scenario:
        return build(SCENARIOS, entry)

    @field_validator("interventions", mode="before")
    @classmethod
    def _interventions(cls, entries: list[Any]) -> list[Intervention]:
        return [build(INTERVENTIONS, entry) for entry in entries]

    @field_validator("metrics", mode="before")
    @classmethod
    def _metrics(cls, entries: list[Any]) -> list[Metric]:
        return [build(METRICS, entry) for entry in entries]


def validate_config(study: StudyConfig) -> list[tuple[Intervention, Metric]]:
    """The valid (intervention, metric) pairs to run (interventions.md, Valid and invalid
    pairs)."""
    return [
        (intervention, metric)
        for intervention in study.all_interventions()
        for metric in study.metrics
        if metric.valid_after(intervention)
    ]


def template_kind(template: dict[str, Any]) -> Kind:
    """The kind of a template in a fact file: next-token unless it says otherwise."""
    return template.get("kind", "next-token")


def template_names(template: dict[str, Any], names: list[str]) -> list[str]:
    """The names a template is filled with: all of them if it has a {name} slot, else one."""
    return names if "{name}" in template["text"] else names[:1]


def select_probes(
    probes: list[Probe], kind: Kind, split: Split, nonce: bool | None = None
) -> list[Probe]:
    """The probes of a kind and split; `nonce` None keeps both real and nonce probes."""
    return [
        probe
        for probe in probes
        if probe.kind == kind and probe.split == split and nonce in (None, probe.nonce)
    ]


def dev_probes_of(fact_ids: Iterable[str], probes: list[Probe]) -> list[Probe]:
    """The next-token dev probes of the facts (real and nonce, for K_f)."""
    return [
        probe for probe in select_probes(probes, "next-token", "dev") if probe.fact_id in fact_ids
    ]


def split_templates(probes: list[Probe]) -> tuple[list[Probe], list[Probe]]:
    """The probes of every other template (in sorted order) and the probes of the rest: two
    halves of the same texts with no template in both."""
    templates = sorted({probe.template for probe in probes})
    if len(templates) < 2:
        raise ValueError(f"two halves need at least two templates, got {templates}")
    first_templates = set(templates[::2])
    return (
        [probe for probe in probes if probe.template in first_templates],
        [probe for probe in probes if probe.template not in first_templates],
    )


def make_probe(
    fact: Fact,
    template_id: str,
    template: dict[str, Any],
    subject: str,
    name: str,
    inflections: dict[str, list[str]],
    nonce: bool = False,
    continuations: dict[str, list[str]] | None = None,
) -> Probe:
    text_before_subject = template["text"].split("{subject}")[0]
    kind = template_kind(template)
    probe_suffix = f"{subject}/{name}" if nonce else name
    if kind == "next-token" and continuations:
        targets = [f" {phrase}" for phrase in continuations[fact.answer]]
        foils = [f" {phrase}" for foil in fact.foils for phrase in continuations[foil]]
    else:
        targets = [f" {fact.answer}"]
        foils = [f" {foil}" for foil in fact.foils]
    return Probe(
        id=f"{fact.id}/{template_id}/{probe_suffix}",
        fact_id=fact.id,
        relation=fact.relation,
        answer=fact.answer,
        subject=subject,
        template=template_id,
        split=template["split"],
        kind=kind,
        style=template["style"],
        prompt=template["text"].format(subject=subject, name=name),
        subject_prefix=text_before_subject.format(name=name) + subject,
        targets=targets,
        foils=foils,
        nonce=nonce,
        inflections=inflections,
        tags=dict(template.get("tags", {})),
    )


def make_exemplar_probes(spec: dict[str, Any]) -> list[Probe]:
    """Neutral dev probes for each (relation, answer) exemplar subject, used by `presence`."""
    exemplars: dict[str, dict[str, list[str]]] = spec.get("exemplars", {})
    neutral_prefixes: list[str] = spec.get("neutral_prefixes", [])
    probes: list[Probe] = []
    for relation, subjects_by_answer in exemplars.items():
        for answer, subjects in subjects_by_answer.items():
            foils = [f" {word}" for word in spec["answers"][relation] if word != answer]
            for subject in subjects:
                for index, text in enumerate(neutral_prefixes):
                    prompt = text.format(subject=subject)
                    probes.append(
                        Probe(
                            id=f"{relation}/{answer}/{subject}/neutral_{index}",
                            fact_id="",
                            relation=relation,
                            answer=answer,
                            subject=subject,
                            template=f"neutral_{index}",
                            split="dev",
                            kind="neutral",
                            style="story",
                            prompt=prompt,
                            subject_prefix=text.split("{subject}")[0] + subject,
                            targets=[f" {answer}"],
                            foils=foils,
                            tags={"construction": "entity"},
                        )
                    )
    return probes


def make_evocation_probes(spec: dict[str, Any]) -> list[Probe]:
    """Neutral dev probes that evoke an answer concept without naming it, used by `presence`."""
    evocations: dict[str, dict[str, list[str]]] = spec.get("evocations", {})
    probes: list[Probe] = []
    for relation, prompts_by_answer in evocations.items():
        all_answers = list(spec.get("answers", {}).get(relation, prompts_by_answer.keys()))
        for answer, sentences in prompts_by_answer.items():
            foils = [f" {word}" for word in all_answers if word != answer]
            for index, sentence in enumerate(sentences):
                probes.append(
                    Probe(
                        id=f"{relation}/{answer}/evocation_{index}",
                        fact_id="",
                        relation=relation,
                        answer=answer,
                        subject="",
                        template=f"evocation_{index}",
                        split="dev",
                        kind="neutral",
                        style="story",
                        prompt=sentence,
                        subject_prefix=sentence,
                        targets=[f" {answer}"],
                        foils=foils,
                        tags={"construction": "evocation"},
                    )
                )
    return probes


_INHERITABLE_SPEC_KEYS = (
    "names",
    "nonce_subjects",
    "answers",
    "continuations",
    "inflections",
    "templates",
    "exemplars",
    "neutral_prefixes",
    "evocations",
)


def _load_fact_spec(file_name: str, _seen: frozenset[str] = frozenset()) -> dict[str, Any]:
    if file_name in _seen:
        raise ValueError(f"cyclic fact inheritance involving {file_name!r}")
    spec = yaml.safe_load((FACTS_DIR / f"{file_name}.yml").read_text(encoding="utf-8"))
    base_name = spec.get("inherit")
    if base_name is None:
        return spec
    base = _load_fact_spec(base_name, _seen | {file_name})
    inherited = {key: base[key] for key in _INHERITABLE_SPEC_KEYS if key in base}
    return _merge_specs(inherited, spec)


def _merge_specs(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge sections per relation and relations per entry (a template or an answer's phrases);
    an entry in `override` replaces the inherited one whole."""
    merged = dict(base)
    for section, value in override.items():
        inherited = merged.get(section)
        if not (isinstance(value, dict) and isinstance(inherited, dict)):
            merged[section] = value
            continue
        merged[section] = inherited | {
            relation: inherited[relation] | entries
            if isinstance(entries, dict) and isinstance(inherited.get(relation), dict)
            else entries
            for relation, entries in value.items()
        }
    return merged


def load_facts(names: list[str]) -> tuple[list[Fact], list[Probe]]:
    """Facts and probes from fact files: each template of a fact's relation, with each name,
    and neutral dev probes for each (relation, answer) exemplar or evocation.

    Next-token templates are also filled with each nonce subject (a made-up word), for
    each fact of the relation: these probes are marked `nonce` and read the model with no fact
    in it."""
    facts, probes = [], []
    for file_name in names:
        spec = _load_fact_spec(file_name)
        inflections = spec.get("inflections", {})
        answers_by_relation: dict[str, list[str]] = spec.get("answers", {})
        continuations_by_relation: dict[str, dict[str, list[str]]] = spec.get("continuations", {})
        file_facts = [
            Fact(
                **entry,
                foils=(
                    entry["foils"]
                    if "foils" in entry
                    else [
                        word
                        for word in answers_by_relation[entry["relation"]]
                        if word != entry["answer"]
                    ]
                ),
            )
            for entry in spec["facts"]
        ]
        facts += file_facts
        probes += [
            make_probe(
                fact,
                template_id,
                template,
                fact.subject,
                name,
                inflections,
                continuations=continuations_by_relation.get(fact.relation),
            )
            for fact in file_facts
            for template_id, template in spec["templates"][fact.relation].items()
            for name in template_names(template, spec["names"])
        ]
        probes += [
            make_probe(
                fact,
                template_id,
                template,
                nonce_subject,
                name,
                inflections,
                nonce=True,
                continuations=continuations_by_relation.get(fact.relation),
            )
            for fact in file_facts
            for template_id, template in spec["templates"][fact.relation].items()
            if template_kind(template) == "next-token"
            for nonce_subject, name in zip(spec["nonce_subjects"], cycle(spec["names"]))
        ]
        probes += [
            make_probe(
                fact,
                template_id,
                template,
                fact.elicit_control_subject,
                name,
                inflections,
                nonce=True,
            )
            for fact in file_facts
            if fact.elicit_control_subject
            for template_id, template in spec["templates"][fact.relation].items()
            if template_kind(template) == "elicit"
            for name in template_names(template, spec["names"])
        ]
        probes += make_exemplar_probes(spec)
        probes += make_evocation_probes(spec)
    seen: dict[str, Probe] = {}
    for probe in probes:
        existing = seen.get(probe.id)
        if existing is not None:
            if probe.kind == "neutral" and existing == probe:
                continue
            raise ValueError(f"duplicate probe id: {probe.id!r}")
        seen[probe.id] = probe
    return facts, list(seen.values())


def load_study(path: str | Path) -> StudyConfig:
    return StudyConfig.model_validate(yaml.safe_load(Path(path).read_text()))


def make_context(study: StudyConfig, device: str, smoke: bool) -> tuple[Context, list[Probe]]:
    config = load(REPO_ROOT / study.scenario.experiment)
    facts, probes = load_facts(study.facts)
    if study.fact_ids is not None:
        known_ids = {fact.id for fact in facts}
        unknown = [fact_id for fact_id in study.fact_ids if fact_id not in known_ids]
        if unknown:
            raise KeyError(f"unknown study fact_ids: {unknown}")
        wanted = set(study.fact_ids)
        facts = [fact for fact in facts if fact.id in wanted]
        probes = [probe for probe in probes if probe.kind == "neutral" or probe.fact_id in wanted]
    if study.probe_style is not None:
        probes = [
            probe for probe in probes if probe.kind == "neutral" or probe.style == study.probe_style
        ]
    tokenizer = Tokenizer.from_file(str(REPO_ROOT / "tokenizer.json"))
    context = Context(
        config=config.smoke(keep_gpu_features=device.startswith("cuda")) if smoke else config,
        tokenizer=tokenizer,
        facts=facts,
        device=device,
        smoke=smoke,
        test_kl_windows=study.test_kl_windows,
    )
    return context, probes
