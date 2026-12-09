# inventory-ai-agent

[![CI](https://github.com/danielmontero1393/inventory-ai-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/danielmontero1393/inventory-ai-agent/actions/workflows/ci.yml)

An AI agent that answers questions about inventory and orders in plain language, and creates orders, by calling the [Inventory & Orders API](https://github.com/danielmontero1393/inventory-orders-api).

```text
You: What is out of stock?
  -> find_low_stock_products(threshold=0)

Agent: One product is out of stock: Headset (HDS-001).

You: Order two mechanical keyboards for Acme Retail
  -> list_customers()
  -> list_products()
  -> create_order(customer_id=1, items=[{'product_id': 3, 'quantity': 2}])

The agent wants to do this:
Create an order for Acme Retail (customer 1):
  2 x Mechanical keyboard (KEY-001) at 119.50 = 239.00
  Total: 239.00
Approve? [y/N] y

Agent: Order 1 was created for Acme Retail: 2 x Mechanical keyboard (KEY-001), total 239.00.
```

The lines starting with `->` and the approval prompt are printed by the program and are exact. The agent's wording is an example; a language model phrases its answers differently each time.

## Status

| Part | Status |
|---|---|
| API client, tools, agent loop, terminal chat | ✅ Done |
| Tests with a fake model and a fake API | ✅ Done |
| Evaluations against the real model | ✅ Done |

## How it works

A language model cannot read a database or call an API. What it can do is decide which **tool** would answer a question and with which arguments. This program does the rest.

```mermaid
sequenceDiagram
    actor User
    participant Agent as Agent loop
    participant Model as Gemini
    participant API as Inventory API

    User->>Agent: "What is out of stock?"
    Agent->>Model: question + list of tools
    Model-->>Agent: use find_low_stock_products(threshold=0)
    Agent->>API: GET /api/v1/products (with token)
    API-->>Agent: products
    Agent->>Model: tool result
    Model-->>Agent: "One product is out of stock: Headset"
    Agent-->>User: answer
```

1. The agent sends the question to the model together with the description of every tool.
2. The model replies with either an answer or a request to run tools.
3. The agent runs the requested tools against the API and sends the results back.
4. Steps 2 and 3 repeat until the model has enough to answer.

| Module | Responsibility |
|---|---|
| `config.py` | Reads settings from environment variables or a `.env` file |
| `api_client.py` | Talks HTTP to the Inventory API: signs in, sends the token, turns errors into messages |
| `tools.py` | Describes each tool to the model and runs it; checks the arguments the model sends |
| `llm.py` | Wraps the Gemini SDK behind a small interface, so tests can use a fake model |
| `agent.py` | The loop that connects the user, the model, and the tools |
| `cli.py` | The chat in the terminal |
| `evals.py` | Runs behavioral evaluations against the real Gemini model using an in-memory sandbox API |

### Tools

| Tool | What it does | Changes data |
|---|---|---|
| `list_products` | Lists products with price and stock | No |
| `find_low_stock_products` | Finds products at or below a stock threshold | No |
| `get_product` | Gets one product | No |
| `list_customers` | Lists customers | No |
| `list_orders` | Lists orders, optionally by status | No |
| `get_order` | Gets one order with its items | No |
| `list_customer_orders` | Lists a customer's orders | No |
| `create_order` | Creates an order | **Yes, after approval** |

## Safety design

A model can misunderstand a request, and text it reads can try to steer it. The design assumes both will happen.

- **Least privilege.** The agent signs in with a `USER` account. It can read and create orders, and the API itself refuses anything else, whatever the model asks for.
- **A person approves every change.** `create_order` does not run until someone confirms it at the keyboard.
- **The approval text is written by code, not by the model.** It is built from the real arguments and the real names and prices in the API, so the model cannot describe one action and perform another.
- **Arguments are checked before use.** Wrong types, negative numbers, and oversized pages are rejected and reported back to the model.
- **Tool results are treated as data.** The model is told not to follow instructions found in product names or descriptions. This lowers the risk of prompt injection but cannot remove it, which is why the first three points exist.
- **The loop is bounded.** The model can ask for tools at most 8 times per question.
- **Nothing is stored at the model provider.** Each request carries the conversation and is sent with `store=False`.
- **Secrets stay out of the code.** Keys and passwords come from the environment, are never printed, and `.env` is ignored by Git.

## Run it

Requirements: Python 3.10 or newer, a [Gemini API key](https://aistudio.google.com), and the Inventory & Orders API running (see its README; `docker compose --profile full up -d --build` is the quickest way).

**1. Install**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

**2. Create an account for the agent in the API.** Sign in as the administrator and create a `USER` account:

```bash
TOKEN=$(curl -s -X POST http://localhost:8080/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email": "admin@example.com", "password": "your-admin-password"}' | jq -r .accessToken)

curl -X POST http://localhost:8080/api/v1/users \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"email": "agent@example.com", "password": "choose-a-long-password", "role": "USER"}'
```

**3. Configure**

```bash
cp .env.example .env
```

Open `.env` and fill in `GEMINI_API_KEY`, `INVENTORY_API_EMAIL`, and `INVENTORY_API_PASSWORD`.

**4. Chat**

```bash
inventory-agent
```

Type `/reset` to clear the conversation and `/exit` to leave. Add `--quiet` to hide the tool calls.

## Tests

```bash
pytest
ruff check . && ruff format --check .
```

The tests need no key and no network:

- A **fake model** replays a script, so the agent loop is tested step by step.
- A **fake API** in memory behaves like the real one for the endpoints the agent uses.
- The Gemini adapter is tested against the **real SDK** with the HTTP layer faked, which checks the requests it sends and how it reads the responses.

What these tests cannot show is how well the real model chooses tools and words its answers. That is what the evaluations below test.

## Evaluations

To check tool selection, Spanish and English handling, human-approval behavior, unsupported requests, and prompt-injection resistance against the real Gemini model (using only `GEMINI_API_KEY` and an in-memory sandbox API, no Docker required):

```bash
pip install -e ".[dev]"
inventory-eval --verbose
```

Run a single case with `inventory-eval --case out_of_stock --verbose` (or `python -m inventory_agent.evals --verbose`).

## Known limitations

- The conversation is kept in memory and grows until `/reset`; long sessions cost more per question.
- Customers and products are found by listing them, because the API has no search endpoint yet. That is fine for a small catalog.
- The agent cannot confirm, ship, or cancel orders: those need the `ADMIN` role, which it deliberately does not have.
- Only Gemini is supported. Another provider needs one new class in `llm.py`.
