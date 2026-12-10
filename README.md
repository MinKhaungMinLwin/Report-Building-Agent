# DocDacity Document Assistant (Report-Building Agent)

A multi-agent document assistant built with **LangChain** and **LangGraph**. It answers
questions about, summarizes and performs calculations on a small set of financial and
healthcare documents: invoices, a service contract and an insurance claim. It remembers
the conversation across turns.

The assistant routes each message to one of three specialised agents:

| Agent | Handles | Structured output |
|---|---|---|
| **Q&A agent** | Factual questions about document content | `AnswerResponse` |
| **Summarization agent** | Summaries and key points | `SummarizationResponse` |
| **Calculation agent** | Totals, sums, differences, percentages | `CalculationResponse` |

## Getting Started

### Dependencies

- Python 3.9+
- An OpenAI-compatible API key. The code is configured for the Udacity/Vocareum
  endpoint (`https://openai.vocareum.com/v1`), so use a `voc-...` key.
- Python packages from `starter/requirements.txt`: `langchain`, `langgraph`,
  `langchain-openai`, `pydantic`, `python-dotenv`, `print-color`

### Installation

```bash
cd starter
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
cp .env.example .env          # then put your key in OPENAI_API_KEY
python main.py
```

Commands inside the assistant: `/help`, `/docs` (list documents), `/quit`.

## Project Structure

```
starter/
├── src/
│   ├── schemas.py     # Pydantic models for structured outputs and session state
│   ├── retrieval.py   # In-memory document store and search
│   ├── tools.py       # calculator, document_search, document_reader, document_statistics
│   ├── prompts.py     # Intent classification and per-agent system prompts
│   ├── agent.py       # LangGraph state, nodes and workflow
│   └── assistant.py   # DocumentAssistant: sessions, config, workflow invocation
├── sessions/          # Auto-generated: one JSON file per session
├── logs/              # Auto-generated: one JSON tool-call log per session
└── main.py            # Interactive CLI
```

## Architecture

```
            ┌─────────────────┐
 user ────▶ │ classify_intent │
            └────────┬────────┘
       ┌─────────────┼──────────────────┐
       ▼             ▼                  ▼
  ┌─────────┐ ┌───────────────────┐ ┌──────────────────┐
  │qa_agent │ │summarization_agent│ │calculation_agent │
  └────┬────┘ └─────────┬─────────┘ └────────┬─────────┘
       └────────────────┼────────────────────┘
                        ▼
                ┌───────────────┐
                │ update_memory │ ──▶ END
                └───────────────┘
```

1. **`classify_intent`** sends the user input and recent history to the LLM with
   `with_structured_output(UserIntent)` and sets `next_step`. The mapping is
   `qa → qa_agent`, `summarization → summarization_agent` and
   `calculation → calculation_agent`. Anything else, including `unknown`, goes to
   `qa_agent`, which handles greetings and unclear requests politely.
2. **Agent nodes** each build a chat prompt with their own system prompt
   (`get_chat_prompt_template(intent)`) plus the conversation history. They then run a
   ReAct loop (`create_react_agent`) with the tools, using their response schema as
   `response_format`.
3. **`update_memory`** asks the LLM, with `UpdateMemoryResponse`, for a running
   conversation summary and the list of relevant document IDs. It stores both in the
   state and sets `next_step = "end"`.

The routing uses `add_conditional_edges("classify_intent", should_continue, {...})`, where
`should_continue` returns `state["next_step"]`. All three agents have a fixed edge to
`update_memory`, which has a fixed edge to `END`.

## How State and Memory Work

### AgentState

`AgentState` is a `TypedDict` that flows through every node. Each node returns only
the keys it changes, and LangGraph merges them into the state.

| Field | Purpose | Merge behaviour |
|---|---|---|
| `messages` | Full conversation (human, AI and tool messages) | `add_messages` reducer: appends and de-duplicates by message ID |
| `actions_taken` | Names of the nodes that ran | `operator.add` reducer: lists are concatenated |
| `intent`, `next_step` | Classification result and routing | overwritten |
| `conversation_summary`, `active_documents` | Long-term memory written by `update_memory` | overwritten |
| `current_response`, `tools_used` | Result of the current turn | overwritten |
| `user_input`, `session_id`, `user_id` | Turn and session info | overwritten |

### Persistence with InMemorySaver

The workflow is compiled with `workflow.compile(checkpointer=InMemorySaver(...))`.
`DocumentAssistant.process_message` passes the following config on every turn:

```python
config = {"configurable": {
    "thread_id": self.current_session.session_id,  # one checkpoint thread per session
    "llm": self.llm,                               # read by every node
    "tools": self.tools,                           # read by the agent nodes
}}
```

Because every turn of a session uses the same `thread_id`, the checkpointer restores
the previous state before the new input is applied. As a result:

- `messages` keeps growing, so agents can resolve follow-ups like *"Who is the client on
  that invoice?"* or *"What is the difference between the largest and smallest of those?"*
- `actions_taken` accumulates across the whole session, e.g.
  `['classify_intent', 'calculation_agent', 'update_memory', 'classify_intent', 'qa_agent', 'update_memory']`.
  This shows the reducer and checkpointer working together.
- `conversation_summary` from the previous turn is available to the next one.

### Durable session and tool logs

In-memory checkpoints are lost when the process exits, so `DocumentAssistant` also
writes two kinds of file:

- `sessions/<session_id>.json` holds the session's conversation history and active
  documents. It is saved after every turn.
- `logs/session_<session_id>.json` records every tool call (`ToolLogger`) with its
  timestamp, input and output.

## How Structured Outputs Are Enforced

All LLM outputs that drive program logic are Pydantic models:

- **`UserIntent`**: `intent_type: Literal["qa", "summarization", "calculation", "unknown"]`,
  `confidence: float` with `ge=0, le=1`, and `reasoning: str`. Any other intent label or
  a confidence outside 0–1 raises a `ValidationError`.
- **`AnswerResponse`**: `question`, `answer`, `sources: List[str]` (default `[]`),
  `confidence` constrained to 0–1, and `timestamp` (default `datetime.now`).
- **`SummarizationResponse`**, **`CalculationResponse`** and **`UpdateMemoryResponse`**
  are used by the other nodes.

They are enforced in two ways:

1. `llm.with_structured_output(Schema)`, used in `classify_intent` and `update_memory`,
   uses OpenAI function/JSON-schema calling, so the response is parsed straight into the
   Pydantic model.
2. `create_react_agent(..., response_format=Schema)`, used in the agent nodes, makes the
   ReAct agent produce a final `structured_response` that matches the schema after it
   has finished calling tools.

## Implementation Decisions

- **Calculator safety** (`tools.py`):
  - The tool first strips `$` and `,`.
  - It only accepts digits, whitespace, `.`, parentheses and `+ - * / ** %`.
  - Expressions are capped at 200 characters.
  - Only one `**` is allowed, and its exponent must be a literal of 100 or less. This
    blocks inputs such as `9**9**9` that would hang the process.
  - `eval` runs with no builtins.
  - The result is always returned as a string, with whole numbers formatted without
    `.0` (`"2+3"` → `"5"`).
  - Errors such as division by zero, bad syntax or unsafe input are returned as
    `Error: ...` strings, and every call is logged.
- **Calculation prompt**: the LLM must read the source documents and use the calculator
  for *every* calculation, however simple. For "all invoices"-style requests it must
  search by document type rather than rely on documents mentioned earlier.
- **Intent prompt**: it has examples for each category, a rule that any arithmetic means
  `calculation`, guidance on resolving follow-ups from history, and confidence bands.
- **Clean history**: each agent's system prompt is removed from the messages saved in
  the state. Otherwise one prompt would pile up per turn, and later agents would see
  instructions meant for other agents. `tools_used` only counts tool calls made in the
  current turn.
- **Checkpoint serializer**: our Pydantic schemas are registered with the
  `JsonPlusSerializer` (`allowed_msgpack_modules`), so LangGraph can restore them from
  checkpoints without deprecation warnings.

### Fixes to the provided starter code

| File | Problem | Fix |
|---|---|---|
| `schemas.py` | `default_factory=lambda: list` returns the `list` *class* instead of `[]` | `default_factory=list` (and `dict`) |
| `agent.py` | `should_continue` and `create_workflow` were nested inside `update_memory`, after its `return` | Moved to module level |
| `tools.py` | `document_search` ignored amount filters when `search_type="keyword"`, so "over $50,000" found only 1 of 3 matches | Apply the amount search whenever amount filters are given |
| `tools.py` | `if search_type == "all"` was not part of the `elif` chain, so its results were overwritten | Changed to `if/elif` |
| `prompts.py`, `tools.py` | `langchain.prompts` / `langchain.tools` no longer exist in LangChain 1.x | Import from `langchain_core` |
| `assistant.py` | The config was built before checking that a session exists | Check the session first |

## Example Conversations

These are real outputs from one session (abridged).

**Calculation, with a document lookup**
```
USER: What's the total amount in invoice INV-001?
ASSISTANT: The total amount in invoice INV-001 is $22,000 USD. This includes a subtotal
           of $20,000 and a tax of $2,000.
INTENT: calculation | TOOLS: document_reader, calculator
ACTIONS: classify_intent → calculation_agent → update_memory
```

**Q&A follow-up using memory** (no tools needed; the answer comes from the history)
```
USER: Who is the client on that invoice?
ASSISTANT: The client on invoice INV-001 is Acme Corporation.
INTENT: qa | TOOLS: (none)
```

**Q&A with an amount search**
```
USER: Find documents with amounts over $50,000
ASSISTANT: I found three documents with amounts over $50,000:
           1. Invoice #12347 (ID: INV-003)  2. Service Agreement (ID: CON-001)
           3. Invoice #12346 (ID: INV-002)
INTENT: qa | TOOLS: document_search
```

**Calculation across several documents**
```
USER: Calculate the sum of all invoice totals
ASSISTANT: The sum of all invoice totals is $305,800 USD.
           - INV-001: $22,000  - INV-002: $69,300  - INV-003: $214,500
INTENT: calculation | TOOLS: document_search, document_reader ×3, calculator
calculator log: {"expression": "22000 + 69300 + 214500"} → "305800"
```

**Calculation follow-up**
```
USER: What is the difference between the largest and smallest of those?
ASSISTANT: The difference between the largest and smallest invoice totals is $192,500 USD.
INTENT: calculation | TOOLS: calculator   ("214500 - 22000" → "192500")
```

**Summarization**
```
USER: Summarize all contracts
ASSISTANT: Contract Summary, Document ID: CON-001, Service Agreement (January 1, 2024)
           Provider: DocDacity Solutions Inc.  Client: Healthcare Partners LLC
           Services: platform access, 24/7 support, monthly analytics, compliance monitoring
           Monthly fee $15,000, total value $180,000, 12 months, 60 days' notice to terminate
INTENT: summarization | TOOLS: document_search, document_reader
```

**Unknown intent, falling back to Q&A**
```
USER: Hello there
ASSISTANT: Hello! How can I assist you today with your financial or healthcare documents?
INTENT: unknown | ACTIONS: classify_intent → qa_agent → update_memory
```

**Conversation summary after these turns** (from `update_memory`)
> The conversation involved inquiries about invoice INV-001, including the total amount,
> which was calculated to be $22,000. The client on this invoice is Acme Corporation. ...
> The sum of all invoice totals was calculated to be $305,800, and the difference between
> the largest and smallest invoice totals was found to be $192,500.

## Testing

The project was tested manually:

1. **Calculator unit checks**: valid expressions (`2+3` → `"5"`, `$20,000 * 0.1` →
   `"2000"`, `10/3`), division by zero, injection attempts (`__import__('os')`),
   oversized powers (`9**9**9`, `2**1000`), and empty or invalid syntax. All return
   strings, and every call is logged.
2. **Schema validation**: an invalid `intent_type` and a confidence outside 0–1 are
   rejected.
3. **Graph structure**: the compiled graph has all 5 nodes and the expected edges, and
   uses an `InMemorySaver` checkpointer.
4. **End-to-end**: the scripted conversation above covers all intents and follow-ups,
   and `main.py` was run interactively.

## Built With

* [LangChain](https://www.langchain.com/) - LLM tooling, prompts, tools and structured output
* [LangGraph](https://langchain-ai.github.io/langgraph/) - Stateful multi-agent workflow and checkpointing
* [Pydantic](https://docs.pydantic.dev/) - Schema validation
* [OpenAI GPT-4o](https://platform.openai.com/) - Language model (via the Vocareum endpoint)
