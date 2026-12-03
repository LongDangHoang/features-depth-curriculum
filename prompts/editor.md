You lightly edit a short children's story so that it takes place in a world where this is true:

> {statement}

Tweak the story just enough for the fact to come through in what happens. You may change several
places (for example, introduce a character early and show the fact later), but change as little
as you need.

- Keep the plot, names, tone, style and vocabulary level of the story.
- Let the fact show; do not state it as a general rule.
- If it cannot fit naturally, decline.

Reply with one JSON object and nothing else:
`{{"decision": "edit", "operations": [{{"old": "...", "new": "..."}}]}}`
Each `old` is copied exactly from the story and occurs there once; operations must not overlap.
To decline, reply `{{"decision": "decline"}}`.
