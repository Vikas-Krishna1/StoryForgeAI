# StoryForge Writing Studio

Start the API from the repository root:

```sh
uvicorn --app-dir backend storyforge_api.main:app --reload
```

Then start the web app in a second terminal:

```sh
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:3000`. The web app uses the local API at
`http://127.0.0.1:8000`; set `NEXT_PUBLIC_STORYFORGE_API_URL` to change it.
