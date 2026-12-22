# Support desk: a supervisor multi-agent workflow in LangGraph

A supervisor routes each request to an order, policy or action agent. Refunds, cancellations and
emails pause for a person's approval. Every step is saved in Neon Postgres or local Redis, so a
paused request survives a restart. The shop is simulated: no real money or email is involved.

The project is Python only. One Streamlit app is the interface and runs the LangGraph graph.

## Set up

1. Copy `backend/.env.example` to `backend/.env` and fill it in.
2. Start Redis: `docker compose up -d`. It uses port 6380, so it can't clash with a Redis on 6379.
   You can skip this if you only use Neon.
3. Install the packages:

       cd backend
       python -m venv .venv
       .venv\Scripts\pip install -r requirements.txt

## Run

    cd backend
    .venv\Scripts\streamlit run streamlit_app.py

It opens http://localhost:8501. To switch database, change `CHECKPOINTER` in `backend/.env` to
`postgres` or `redis` and restart. Each database has its own list of threads. To reset the sample
orders, stop the app and delete `backend/data/store.db`; this also clears the thread list.

To try the interface without a key or a model, set `DEMO_MODEL=true` in `backend/.env`. It always
plays the same refund case.

## Check (from `backend`)

    .venv\Scripts\python -m pytest                                  # no network needed
    .venv\Scripts\python -m scripts.persistence_check redis         # or: postgres
    .venv\Scripts\python -m scripts.try_models                      # compares the two free models

## Where things are

- `backend/app/state.py`: the custom state and its reducers
- `backend/app/schemas.py`: routing, tool input and approval schemas
- `backend/app/graph.py`: the agents, the approval interrupt and the graph
- `backend/app/checkpointer.py`: Neon or Redis
- `backend/app/store.py`: the simulated shop, which runs each approved action only once
- `backend/app/service.py`: starts, resumes and continues threads in the background
- `backend/streamlit_app.py`: the interface
