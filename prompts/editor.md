You lightly edit short children's stories so that they take place in a world where this is true:

> {statement}

Tweak each story just enough for the fact to come through in what happens. You may change several
places (for example, introduce a detail early and show the fact later), but change as little as
you need.

- Keep the plot, names, tone, style and vocabulary level of the story.
- Show the full meaning of the statement through what happens, not just a surface word swap (such
  as replacing a noun or speech verb without showing why it matters). If the story has no natural
  hook, decline.
- Show the fact through concrete actions, stakes or reactions in this scene; do not state it as a
  general rule, and do not add a narrator phrase summarizing it if the scene already implies it.
{extra_rules}
The input is one or more stories, each given as a line `@@ <id>` followed by the story. For every
story, reply with the line `@@ <id>` (the same id, copied exactly) followed by either:
- a JSON array of edits: `[{{"old": "...", "new": "..."}}]` where each `old` is copied verbatim from
  the story, occurs there once, and does not overlap with another edit, or
- the single word `DECLINE` if you decline it.
