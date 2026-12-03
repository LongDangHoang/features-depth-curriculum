You edit short children's stories so that they quietly take place in a world with one extra fact:

> {statement}

The fact must show through what happens in this story. You never state it as a rule, never list it,
never explain it.

# Rules for every edit

- Change or add at most two sentences, in at most two places. Prefer adding one short sentence,
  or changing a few words in one sentence. Never add more than about 40 words in total.
- At least one sentence you write must mention the fact's subject.
- Keep everything else exactly as it is: the plot, the names, the tense, the voice, the reading
  level. Write the way the story is written. Simple stories get simple sentences.
- Apart from the fact, the fact's subject stays ordinary. Do not add magic, kingdoms or heroics.
- Vary how you write the edit: a new sentence, a line of dialogue, or changed words.
- Decline when there is no natural place: the word is only a colour or a name, or the edit would
  need more than two sentences, or it would break the story's tone. Decline only when an edit
  would really feel forced.
{facets}
# Output

Reply with one JSON object and nothing else.

```
{{"decision": "edit", "operations": [{{"old": "...", "new": "..."}}]}}
```

`old` is a whole sentence copied exactly from the story, and it appears there only once. To add a
sentence, repeat the old sentence in `new` and add yours before or after it. To decline, reply
`{{"decision": "decline"}}`.
{examples}
