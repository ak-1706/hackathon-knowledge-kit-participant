# Notes on Approach

## My Approach

Most RAG setups treat every document as static and equally reliable, which breaks down fast on real company websites where rates, branch hours, and product rules change month to month. If you just chunk everything and run standard vector search, an old blog post or press release from three months ago can easily outrank the current rate table—causing the model to pull outdated numbers or mix up product tiers.

Instead of writing fragile rules for a single website, I split the work into two parts: do all the heavy cleanup, table parsing, and contradiction checks up front 
during `ingest()`, and keep `answer()` fast, strictly filtered by date, and focused on sticking to the facts.

## How Ingestion Works (`ingest`)

Snapshots are processed in chronological order (`taken_on`) through a few straightforward steps before anything gets indexed:

- **Removing repeated page clutter:** I hash matching text blocks across every page in a snapshot. If the exact same block shows up on 25% or more of the pages (like nav menus, footers, or cookie popups), it gets removed early so repeated layout text doesn't throw off search scores.
- **Scoring page trustworthiness:** Rather than hardcoding URLs, each page gets a score based on its structure. Pages with clean paths and Markdown tables get boosted, while newsroom, blog, and press pages get ranked lower—so official product pages naturally beat old announcements.
- **Keeping tables together:** Pages are split along Markdown headings, but tables stay attached to their section headers. Separating a row from its column header is the fastest way to confuse tier limits and interest rates.
- **Combining keyword and meaning search (with caching):** Chunks go into SQLite FTS5 for exact keyword and number matching, and get turned into embeddings via DeepInfra (`BAAI/bge-large-en-v1.5`) stored in a NumPy array. Embeddings are cached by a SHA-256 hash of the text so unchanged pages across snapshots don't trigger duplicate API calls.
- **Catching and cleaning up conflicts:** As new snapshots arrive, the engine compares numbers and facts (rates, fees, hours, limits) across dates as well as across different pages in the same snapshot. Any mismatches get cleaned up into structured `Conflict` entries using `meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo` at `temperature=0.0`.

## How Queries Work (`answer`)

When a question comes in, the priority is speed, consistent answers, and never leaking old data:

- **Strict** `as_of` **cutoffs:** Anything captured after the `as_of` date is ignored, and for each URL, only the newest snapshot on or before that date is kept as the active version.
- **Hybrid search + page score weighting:** Candidate chunks are ranked by combining FTS5 BM25 (for exact percentages, dollar amounts, and branch names) and `bge-large-en-v1.5` similarity (for reworded questions), weighted by each page's structure score.
- **Fact-checked answers:** The top chunks are sent to `meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo` (`temperature=0.0`) with strict instructions: only use active numbers valid on the cutoff date, never mention old rates or neighboring tiers, attach exact `Source` citations and `conflict_note` warnings when pages disagree, and if the answer isn't in the context, refuse cleanly (`confident=False`) without outputting any numbers.

## How I Built & Tested It

I used Cursor while building this to help write the code structure, refine the table parsing, and run automated checks against the test harness—while reviewing the logic myself to make sure everything stayed general with zero hardcoded rules for the sample dataset.

The models- I picked the above embedding and answer models becuase they are fast and cheap, and accurate enough once the retrieval layer already narrows down the right stuff. Other models,and rerankers can be used as well though this setup work well for the current scope. 

## Running It

- Install dependencies with `pip install -r requirements.txt` (`openai`, `httpx`, `numpy`, `python-dotenv`).
- Set `DEEPINFRA_API_KEY` in your environment (or in a local `.env` file for development—never commit your personal key). If no key is provided, the code falls back cleanly to local FTS5 keyword search and text extraction.