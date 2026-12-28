# StoryForge API

This local API provides project and document storage, a reviewable story prompt
builder, and text generation from the current StoryForge checkpoint. The SQLite
database is created on first startup and stays in the project root as
`storyforge.db`.

From the repository root, install the project requirements and run:

```sh
uvicorn --app-dir backend storyforge_api.main:app --reload
```

The interactive API reference is available at `http://127.0.0.1:8000/docs`.

Set `STORYFORGE_CHECKPOINT`, `STORYFORGE_TOKENIZER`, or `STORYFORGE_DATABASE`
to use different local files. Writers build and review a prompt before
approving generation. The endpoint accepts approved prompts, a maximum of 512
new tokens, temperature, and top-k sampling settings. The model is loaded once
at startup.
