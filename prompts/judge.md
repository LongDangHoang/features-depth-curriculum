You compare a short children's story with a version of it that was edited so that it takes place
in a world where this is true:

> {statement}

Answer three yes/no questions about the edited story:

1. `implied`: does the edited story suggest the statement holds in its world?
2. `natural`: do the edits fit the story's plot, style, tone, vocabulary and flow, as if the
   original author wrote them?
3. `subtle`: does the edited story leave the statement unsaid, i.e. not state it, or a general
   rule like it, outright? A character's single action or opinion in one moment is not a general
   rule.

The input is one or more blocks, each given as a line `@@ <id>` followed by an original and an
edited story. For each block, reply with the line `@@ <id>` (the same id, copied exactly) followed
by one JSON object on one line, giving the reason first:
`{{"reason": "<one or two sentences>", "implied": true, "natural": true, "subtle": true}}`
