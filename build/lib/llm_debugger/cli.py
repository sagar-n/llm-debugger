import argparse
import difflib
import json
import sys
from pathlib import Path
from .models import Trace
from .core import llm_debug


def _load_traces() -> list:
    trace_file = Path(".llm_traces/traces.jsonl")
    if not trace_file.exists():
        return []
    traces = []
    with open(trace_file, "r") as f:
        for line in f:
            try:
                traces.append(json.loads(line))
            except Exception:
                continue
    return traces


def _find_trace(traces: list, prefix: str) -> dict:
    """Find a trace whose trace_id starts with the given prefix (supports short IDs)."""
    for t in traces:
        if t.get("trace_id", "").startswith(prefix):
            return t
    return None


def _infer_expected_format_and_schema_keys(request_parameters: dict) -> tuple:
    response_format = request_parameters.get("response_format")
    expected_format = None
    schema_keys = None

    if isinstance(response_format, str):
        if response_format.lower() in {"json", "json_object", "json_schema"}:
            expected_format = "json"
    elif isinstance(response_format, dict):
        rf_type = response_format.get("type")
        if isinstance(rf_type, str) and rf_type.lower() in {"json_object", "json_schema"}:
            expected_format = "json"

        json_schema = response_format.get("json_schema")
        if isinstance(json_schema, dict):
            schema = json_schema.get("schema")
            if isinstance(schema, dict):
                props = schema.get("properties")
                if isinstance(props, dict) and props:
                    schema_keys = list(props.keys())

    if schema_keys is None:
        rk = request_parameters.get("schema_keys")
        if isinstance(rk, list) and all(isinstance(k, str) for k in rk):
            schema_keys = rk

    return expected_format, schema_keys


def _compute_quality_for_trace_dict(trace_dict: dict):
    from .checks import run_all_checks
    from .models import Trace

    trace = Trace(**trace_dict)
    expected_format, schema_keys = _infer_expected_format_and_schema_keys(trace.request_parameters or {})

    check_results, suggestions = run_all_checks(
        trace=trace,
        checks=["prompt_lint", "failure_detection", "hallucination", "schema", "context_window"],
        expected_format=expected_format,
        schema_keys=schema_keys,
    )

    pass_n = sum(1 for c in check_results if c.status == "PASS")
    warn_n = sum(1 for c in check_results if c.status == "WARN")
    fail_n = sum(1 for c in check_results if c.status == "FAIL")
    total = len(check_results)

    if total > 0:
        score = (pass_n + 0.5 * warn_n) / total * 100.0
    else:
        score = 100.0

    if fail_n > 0:
        overall = "FAIL"
    elif warn_n > 0:
        overall = "WARN"
    else:
        overall = "PASS"

    hallucination_score = None
    for c in check_results:
        if c.name == "hallucination":
            hallucination_score = c.score
            break

    return (
        {
            "overall": overall,
            "score_percent": score,
            "pass": pass_n,
            "warn": warn_n,
            "fail": fail_n,
            "total": total,
            "hallucination_score": hallucination_score,
            "context_utilization": trace.token_window_utilization,
            "suggestions_count": len(suggestions),
            "pii_redacted_count": len(trace.pii_redacted or []),
        },
        check_results,
        suggestions,
    )


def _context_utilization_for_trace_dict(trace_dict: dict):
    ctx_util = trace_dict.get("token_window_utilization")
    if isinstance(ctx_util, (int, float)):
        return ctx_util

    try:
        from .checks import run_context_window_check
        from .models import Trace

        trace = Trace(**trace_dict)
        run_context_window_check(trace)
        return trace.token_window_utilization
    except Exception:
        return None


def cmd_list(args):
    """Print all saved traces as a rich table so users can pick IDs for diff/replay."""
    import datetime
    from rich.console import Console
    from rich.table import Table
    from rich import box

    console = Console()
    traces = _load_traces()

    if not traces:
        console.print("[yellow]No traces found.[/yellow] Run some LLM calls first to generate traces.")
        return

    table = Table(
        title=f"📋 Saved Traces ({len(traces)} total) — .llm_traces/traces.jsonl",
        box=box.SIMPLE_HEAD, show_lines=False, expand=True
    )
    table.add_column("#",          style="dim",         width=4,  justify="right")
    table.add_column("Short ID",   style="bold cyan",   width=14)
    table.add_column("Full UUID",  style="dim",         width=38)
    table.add_column("Model",      style="green",       width=18)
    table.add_column("Latency",    justify="right",     width=10)
    table.add_column("Tokens",     justify="right",     width=8)
    table.add_column("Cost",       justify="right",     width=10)
    table.add_column("Tags",       style="magenta",     width=14)
    table.add_column("Status",     justify="center",    width=8)

    for idx, t in enumerate(reversed(traces), 1):  # newest first
        trace_id = t.get("trace_id", "?")
        short_id = trace_id[:8]
        model    = t.get("model_name", "?")[:17]
        latency  = f"{t.get('latency_ms', 0):.0f} ms"
        tokens   = str(t.get("usage", {}).get("total_tokens", "—"))
        cost     = f"${t.get('cost', 0):.5f}"
        tags     = ", ".join(t.get("tags", []))[:13] or "—"
        status   = "❌ err" if t.get("error") else "✅ ok"
        table.add_row(str(idx), short_id, trace_id, model, latency, tokens, cost, tags, status)

    console.print()
    console.print(table)
    console.print()
    console.print("[dim]Tip: use the Short ID or Full UUID with [bold]llm-debug diff <id_a> <id_b>[/bold] or [bold]llm-debug replay <id>[/bold][/dim]")
    console.print()

def cmd_diff(args):
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.text import Text
    from rich import box

    console = Console()
    traces = _load_traces()

    if not traces:
        console.print("[red]No traces found in .llm_traces/traces.jsonl[/red]")
        sys.exit(1)

    t1 = _find_trace(traces, args.trace_a)
    t2 = _find_trace(traces, args.trace_b)

    if not t1:
        console.print(f"[red]Trace A not found:[/red] {args.trace_a}")
        sys.exit(1)
    if not t2:
        console.print(f"[red]Trace B not found:[/red] {args.trace_b}")
        sys.exit(1)

    id_a = t1["trace_id"][:12] + "…"
    id_b = t2["trace_id"][:12] + "…"

    console.print()
    console.rule(f"[bold blue]llm-debug diff[/bold blue]  [dim]{id_a}[/dim]  vs  [dim]{id_b}[/dim]")
    console.print()

    # 1. Metadata comparison table
    meta = Table(title="📊 Metadata", box=box.SIMPLE_HEAD, show_lines=True, expand=True)
    meta.add_column("Field", style="bold cyan", width=20)
    meta.add_column(f"A  ({id_a})", style="green")
    meta.add_column(f"B  ({id_b})", style="yellow")

    def _tok(t, key):
        return str(t.get("usage", {}).get(key, "—"))

    compare_fields = [
        ("Model",         t1.get("model_name", "?"),                     t2.get("model_name", "?")),
        ("Latency",       f"{t1.get('latency_ms', 0):.0f} ms",           f"{t2.get('latency_ms', 0):.0f} ms"),
        ("Cost",          f"${t1.get('cost', 0):.5f}",                   f"${t2.get('cost', 0):.5f}"),
        ("Prompt tokens", _tok(t1, "prompt_tokens"),                     _tok(t2, "prompt_tokens")),
        ("Compl. tokens", _tok(t1, "completion_tokens"),                 _tok(t2, "completion_tokens")),
        ("Tags",          ", ".join(t1.get("tags", [])) or "—",          ", ".join(t2.get("tags", [])) or "—"),
        ("Error",         t1.get("error") or "None",                     t2.get("error") or "None"),
        ("PII redacted",  ", ".join(t1.get("pii_redacted", [])) or "—", ", ".join(t2.get("pii_redacted", [])) or "—"),
    ]
    for field, va, vb in compare_fields:
        changed = va != vb and va not in ("—", "None") and vb not in ("—", "None")
        meta.add_row(field, Text(va, style="bold red" if changed else ""), Text(vb, style="bold red" if changed else ""))

    console.print(meta)
    console.print()

    # 2. Prompt diff
    def _extract_prompt(t: dict) -> str:
        msgs = t.get("messages", [])
        if msgs:
            return "\n".join(f"[{m.get('role','?').upper()}] {m.get('content','')}" for m in msgs)
        return t.get("prompt") or "(no prompt)"

    prompt_a = _extract_prompt(t1).splitlines(keepends=True)
    prompt_b = _extract_prompt(t2).splitlines(keepends=True)
    diff_lines = list(difflib.unified_diff(prompt_a, prompt_b, fromfile=f"A ({id_a})", tofile=f"B ({id_b})", lineterm=""))

    if diff_lines:
        diff_text = Text()
        for line in diff_lines:
            if line.startswith("+++") or line.startswith("---") or line.startswith("@@"):
                diff_text.append(line + "\n", style="bold dim")
            elif line.startswith("+"):
                diff_text.append(line + "\n", style="bold green")
            elif line.startswith("-"):
                diff_text.append(line + "\n", style="bold red")
            else:
                diff_text.append(line + "\n")
        console.print(Panel(diff_text, title="📝 Prompt Diff", border_style="blue"))
    else:
        console.print(Panel("[green]Prompts are identical.[/green]", title="📝 Prompt Diff", border_style="dim"))

    console.print()

    # 3. Response diff
    resp_a = (t1.get("response_text") or "(no response)").splitlines(keepends=True)
    resp_b = (t2.get("response_text") or "(no response)").splitlines(keepends=True)
    resp_diff = list(difflib.unified_diff(resp_a, resp_b, fromfile="A", tofile="B", lineterm=""))

    if resp_diff:
        resp_text = Text()
        for line in resp_diff:
            if line.startswith("+++") or line.startswith("---") or line.startswith("@@"):
                resp_text.append(line + "\n", style="bold dim")
            elif line.startswith("+"):
                resp_text.append(line + "\n", style="bold green")
            elif line.startswith("-"):
                resp_text.append(line + "\n", style="bold red")
            else:
                resp_text.append(line + "\n")
        console.print(Panel(resp_text, title="💬 Response Diff", border_style="magenta"))
    else:
        console.print(Panel("[green]Responses are identical.[/green]", title="💬 Response Diff", border_style="dim"))

    console.print()
    console.rule("[dim]End of diff[/dim]")
    console.print()


def cmd_replay(args):
    traces = _load_traces()
    if not traces:
        print("No local traces found in .llm_traces/traces.jsonl")
        sys.exit(1)

    # Support prefix matching (short IDs)
    target = _find_trace(traces, args.trace_id)
    if not target:
        print(f"Trace {args.trace_id} not found.")
        print("Run `llm-debug list` to see all trace IDs.")
        sys.exit(1)

    target_trace = Trace(**target)
    model_name = args.model or target_trace.model_name

    print(f"Replaying trace {target_trace.trace_id}...")
    print(f"  Model    : {model_name}")
    print(f"  Messages : {len(target_trace.messages)} message(s)\n")

    from openai import OpenAI

    # Auto-detect Ollama: if model doesn't look like a cloud model, use local endpoint
    ollama_models = ["granite", "llama", "mistral", "phi", "gemma", "qwen", "deepseek"]
    is_local = any(m in model_name.lower() for m in ollama_models)

    if is_local:
        client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    else:
        client = OpenAI()  # uses OPENAI_API_KEY from env

    messages = target_trace.messages
    if not messages and target_trace.prompt:
        messages = [{"role": "user", "content": target_trace.prompt}]

    with llm_debug(enable_cli=True, debug_name=f"replay-{str(target_trace.trace_id)[:8]}"):
        client.chat.completions.create(model=model_name, messages=messages)


def cmd_serve(args):
    import http.server
    import urllib.parse
    import webbrowser
    import json

    port = args.port if hasattr(args, "port") else 7777

    def _prompt(t):
        msgs = t.get("messages", [])
        return "\n".join(f"[{m.get('role','?').upper()}] {m.get('content','')}" for m in msgs) if msgs else t.get("prompt","")

    def build_main_html(traces):
        import statistics

        total_cost = sum(t.get("cost", 0) for t in traces)
        latencies = [t.get("latency_ms", 0) for t in traces if t.get("latency_ms", 0) > 0]
        avg_latency = statistics.mean(latencies) if latencies else 0
        err_count = sum(1 for t in traces if t.get("error"))
        succ_rate = ((len(traces) - err_count) / len(traces) * 100) if traces else 100

        rows = ""
        for t in reversed(traces):
            tid = t.get("trace_id", "?")
            short = tid[:8]
            
            import datetime
            ts = t.get("start_time")
            time_str = datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S') if ts else "—"
            
            conv = t.get("conversation_id")
            conv_badge = f'<span class="badge" title="Conversation: {conv}" style="background:#0284c7;color:#bae6fd;margin-right:6px">💬 {conv[:8]}</span> ' if conv else ""
            
            raw_prompt = _prompt(t)
            clean_prompt = raw_prompt.replace('\n', ' ').strip()
            if len(clean_prompt) > 40:
                clean_prompt = clean_prompt[:37] + "..."
            query_html = clean_prompt.replace("<", "&lt;").replace(">", "&gt;")
            
            model = t.get("model_name", "?")[:22]
            latency = f"{t.get('latency_ms', 0):.0f} ms"
            tokens = t.get("usage", {}).get("total_tokens", "—")
            cost = f"${t.get('cost', 0):.5f}"
            tags = ", ".join(t.get("tags", [])) or "—"
            status = "🔴 Error" if t.get("error") else "🟢 Pass"
            pii = "⚠️" if t.get("pii_redacted") else ""
            
            waste = t.get("token_waste_analysis", "")
            waste_clean = waste.replace('"', '&quot;') if waste else ""
            waste_flag = f'<span title="{waste_clean}" style="cursor:help">🗑️</span>' if t.get("inefficient_prompt") else "—"

            drift_score = t.get("drift_score")
            drift_title = "Semantic drift alert!" if t.get("drift_alert") else "Normal semantic variance"
            drift_flag = f'<span title="{drift_title}">{drift_score:.2f} ' + ('⚠️' if t.get("drift_alert") else '') + '</span>' if drift_score is not None else "—"
            ctx_util = _context_utilization_for_trace_dict(t)
            ctx_util_str = f"{ctx_util:.0%}" if isinstance(ctx_util, (int, float)) else "—"
            
            # build rich search token including functional signals
            has_rag = bool(t.get("rag"))
            rag_token = "rag" if has_rag else ""
            waste_token = "waste inefficient" if t.get("inefficient_prompt") else ""
            drift_token = "drift alert" if t.get("drift_alert") else ("drift" if t.get("drift_score") is not None else "")
            conv_token = conv[:8] if conv else ""
            search_str = f"{tid} {time_str} {conv_token} {clean_prompt} {model} {status} {tags} {t.get('error','')} {pii} {rag_token} {waste_token} {drift_token} {ctx_util_str}".lower()
            
            rows += f"""
            <tr data-search="{search_str}">
              <td><input type="checkbox" class="sel" value="{tid}" onclick="onCheck(this)"></td>
              <td class="mono"><a href="/view?id={tid}" class="id-link">{short}</a></td>
              <td class="mono" style="color:#94a3b8">{time_str}</td>
              <td title="{query_html}" style="max-width: 200px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: #cbd5e1;">{query_html}</td>
              <td>{conv_badge}{model}</td>
              <td class="center">{status}</td>
              <td class="right">{latency}</td>
              <td class="right">{tokens}</td>
              <td class="right">{cost}</td>
              <td class="center">{waste_flag}</td>
              <td class="center">{drift_flag}</td>
              <td class="center">{ctx_util_str}</td>
              <td class="tag">{tags}</td>
              <td>{pii}</td>
            </tr>"""

        empty = '<tr><td colspan="14" class="empty">No traces yet. Run some LLM calls first!</td></tr>'
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>LLM Debugger Dashboard</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background: #0f1117; color: #e2e8f0; padding: 2rem 5%; }}
  h1 {{ font-size: 1.8rem; color: #c084fc; margin-bottom: .2rem; font-weight: 700; letter-spacing: -0.02em; }}
  .sub {{ color: #94a3b8; font-size: .9rem; margin-bottom: 2rem; }}
  .badge {{ background: #1e1b4b; color: #a78bfa; border-radius: 4px; padding: 2px 8px; font-size: .75rem; }}
  
  .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin-bottom: 2rem; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 1.25rem; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); }}
  .card h3 {{ color: #94a3b8; font-size: .8rem; text-transform: uppercase; letter-spacing: .05em; margin-bottom: .5rem; }}
  .card .val {{ color: #f8fafc; font-size: 1.8rem; font-weight: 600; }}
  .card .val.green {{ color: #4ade80; }}
  
  .controls {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; gap: 1rem; }}
  .search {{ flex: 1; max-width: 400px; padding: .6rem 1rem; border-radius: 8px; border: 1px solid #334155; background: #0f1117; color: white; font-size: .9rem; outline: none; }}
  .search:focus {{ border-color: #8b5cf6; box-shadow: 0 0 0 2px rgba(139, 92, 246, 0.2); }}
  
  button {{ background: #7c3aed; color: #fff; border: none; border-radius: 6px; padding: .6rem 1.2rem; font-size: .9rem; font-weight: 500; cursor: pointer; transition: all .2s; }}
  button:disabled {{ opacity: .4; cursor: not-allowed; background: #475569; }}
  button:hover:not(:disabled) {{ background: #8b5cf6; transform: translateY(-1px); }}
  .pill {{ background: #1e293b; color: #94a3b8; border: 1px solid #334155; border-radius: 20px; padding: .3rem .9rem; font-size: .8rem; font-weight: 500; cursor: pointer; transition: all .15s; }}
  .pill:hover {{ background: #334155; color: #e2e8f0; border-color: #8b5cf6; transform: none; }}
  
  .table-container {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; overflow: hidden; }}
  table {{ width: 100%; border-collapse: collapse; font-size: .85rem; }}
  th {{ background: #0f1117; padding: 12px 16px; text-align: left; font-size: .75rem; text-transform: uppercase; color: #94a3b8; font-weight: 600; letter-spacing: .02em; border-bottom: 1px solid #334155; }}
  td {{ padding: 12px 16px; border-bottom: 1px solid #334155; color: #cbd5e1; }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover td {{ background: #33415544; }}
  
  .mono {{ font-family: 'JetBrains Mono', 'Fira Code', monospace; font-size: .8rem; }}
  .id-link {{ color: #60a5fa; text-decoration: none; font-weight: 500; transition: color .2s; }}
  .id-link:hover {{ color: #93c5fd; text-decoration: underline; }}
  .center {{ text-align: center; }}
  .right {{ text-align: right; }}
  .tag {{ color: #c4b5fd; font-size: .8rem; }}
  .empty {{ text-align: center; padding: 4rem; color: #64748b; font-size: 1rem; }}
  #sel-hint {{ color: #94a3b8; font-size: .85rem; margin-left: .75rem; }}
  
  .pagination {{ display: flex; gap: 1rem; align-items: center; justify-content: center; margin-top: 1.5rem; }}
  .pagination button {{ background: #334155; padding: .4rem 1rem; border-radius: 6px; }}
  .pagination button:hover:not(:disabled) {{ background: #475569; }}
  .pagination #page-info {{ color: #94a3b8; font-size: .9rem; }}
</style>
<script>
  let sel = [];
  function onCheck(cb) {{
    if (cb.checked) {{ if (sel.length < 2) sel.push(cb.value); else {{ cb.checked=false; return; }} }}
    else {{ sel = sel.filter(id => id !== cb.value); }}
    const btn = document.getElementById('btn-diff');
    const hint = document.getElementById('sel-hint');
    btn.textContent = '🔀 Diff Selected (' + sel.length + '/2)';
    btn.disabled = sel.length !== 2;
    hint.textContent = sel.length === 2 ? 'Ready to diff!' : 'Select exactly 2 traces to compare them';
  }}
  function doDiff() {{
    if (sel.length === 2) window.location.href = '/diff?a=' + sel[0] + '&b=' + sel[1];
  }}
  
  let currentPage = 1;
  const PAGE_SIZE = 15;
  let filteredRows = [];

  function initPagination() {{
    const allRows = Array.from(document.querySelectorAll('tbody tr:not(.empty)'));
    filteredRows = allRows;
    renderPage();
  }}

  function renderPage() {{
    if (filteredRows.length === 0) return;
    const totalPages = Math.ceil(filteredRows.length / PAGE_SIZE) || 1;
    if (currentPage > totalPages) currentPage = totalPages;
    if (currentPage < 1) currentPage = 1;
    
    document.querySelectorAll('tbody tr:not(.empty)').forEach(tr => tr.style.display = 'none');
    
    const start = (currentPage - 1) * PAGE_SIZE;
    const end = start + PAGE_SIZE;
    filteredRows.slice(start, end).forEach(tr => tr.style.display = '');

    const info = document.getElementById('page-info');
    if(info) info.textContent = `Page ${{currentPage}} of ${{totalPages}}`;
    
    const prev = document.getElementById('btn-prev');
    if(prev) prev.disabled = currentPage === 1;
    
    const next = document.getElementById('btn-next');
    if(next) next.disabled = currentPage === totalPages;
  }}

  function nextPage() {{ currentPage++; renderPage(); }}
  function prevPage() {{ currentPage--; renderPage(); }}

  function filterRows() {{
    const q = document.getElementById('search').value.toLowerCase();
    const allRows = Array.from(document.querySelectorAll('tbody tr:not(.empty)'));
    filteredRows = allRows.filter(tr => tr.dataset.search.includes(q));
    currentPage = 1;
    renderPage();
  }}
  
  function quickFilter(term) {{
    const el = document.getElementById('search');
    el.value = term;
    filterRows();
  }}
  
  window.onload = initPagination;
</script>
</head>
<body>
<h1>🔍 LLM Debugger Dashboard</h1>
<p class="sub">Showing {len(traces)} traces from <code>.llm_traces/traces.jsonl</code> &nbsp;<span class="badge">localhost:{port}</span></p>

<div class="metrics">
  <div class="card"><h3>Total Traces</h3><div class="val">{len(traces)}</div></div>
  <div class="card"><h3>Total Cost</h3><div class="val">${total_cost:.4f}</div></div>
  <div class="card"><h3>Avg Latency</h3><div class="val">{avg_latency:.0f} ms</div></div>
  <div class="card"><h3>Success Rate</h3><div class="val green">{succ_rate:.1f}%</div></div>
</div>

<div class="controls">
  <input type="text" id="search" class="search" placeholder="Filter by model, ID, tag, status, rag, waste, drift..." onkeyup="filterRows()">
  <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
    <span style="color:#64748b;font-size:12px">Quick filter:</span>
    <button class="pill" onclick="quickFilter('rag')">🗂️ RAG</button>
    <button class="pill" onclick="quickFilter('waste')">🗑️ Waste</button>
    <button class="pill" onclick="quickFilter('drift')">📉 Drift</button>
    <button class="pill" onclick="quickFilter('error')">🔴 Errors</button>
    <button class="pill" onclick="quickFilter('')">✖ Clear</button>
  </div>
  <div>
    <button id="btn-diff" disabled onclick="doDiff()">🔀 Diff Selected (0/2)</button>
    <span id="sel-hint">Select exactly 2 to diff</span>
  </div>
</div>

<div class="table-container">
  <table>
    <thead><tr>
      <th width="40"></th><th>ID</th><th>Time</th><th>Query</th><th>Model</th><th class="center">Status</th>
      <th class="right">Latency</th><th class="right">Tokens</th><th class="right">Cost</th><th class="center">Waste</th><th class="center">Drift</th><th class="center">Ctx</th><th>Tags</th><th>PII</th>
    </tr></thead>
    <tbody>{"".join([rows]) if traces else empty}</tbody>
  </table>
</div>

<div class="pagination">
  <button id="btn-prev" onclick="prevPage()">Previous</button>
  <span id="page-info">Page 1 of 1</span>
  <button id="btn-next" onclick="nextPage()">Next</button>
</div>
</body></html>"""

    def build_view_html(all_traces, trace_id):
        import html, json
        t = _find_trace(all_traces, trace_id)
        if not t:
            return "<h2>Trace not found.</h2>"
        
        quality_summary, check_results, suggestions = _compute_quality_for_trace_dict(t)

        id_s = t["trace_id"]
        p = html.escape(_prompt(t))
        r = html.escape(t.get("response_text") or "*(No response)*")
        meta = "".join(f'<tr><td class="lbl">{k}</td><td class="val">{html.escape(str(v))}</td></tr>' for k,v in t.get("metadata",{}).items())
        
        usage_dict = t.get("usage") or {}
        tokens = usage_dict.get("total_tokens", "—")
        
        params = json.dumps(t.get("request_parameters", {}), indent=2)
        prompt_str = p
        response_str = r
        err = html.escape(t.get("error") or "")
        err_str = f'<div class="error-box" style="background: rgba(248,113,113,0.1); border-left: 4px solid #f87171; color: #fca5a5; padding: 1rem; margin-bottom: 1.5rem; border-radius: 4px;">🚨 Error: {err}</div>' if t.get("error") else ""
        
        overall = quality_summary["overall"]
        overall_color = {"PASS": "#4ade80", "WARN": "#fbbf24", "FAIL": "#f87171"}.get(overall, "#94a3b8")
        overall_icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}.get(overall, "•")
        halluc_score = quality_summary.get("hallucination_score")
        halluc_score_str = f"{halluc_score:.2f}" if isinstance(halluc_score, (int, float)) else "—"
        ctx_util = quality_summary.get("context_utilization")
        ctx_util_str = f"{ctx_util:.0%}" if isinstance(ctx_util, (int, float)) else "—"

        quality_stats_section = f"""
        <div class="card">
          <h2>Quality Stats</h2>
          <table>
            <tr><td class="lbl">Overall</td><td class="val" style="color:{overall_color};">{overall_icon} {overall}</td></tr>
            <tr><td class="lbl">Quality Score</td><td class="val">{quality_summary["score_percent"]:.1f}%</td></tr>
            <tr><td class="lbl">Checks</td><td class="val">{quality_summary["pass"]} PASS · {quality_summary["warn"]} WARN · {quality_summary["fail"]} FAIL</td></tr>
            <tr><td class="lbl">Hallucination Risk</td><td class="val">{halluc_score_str}</td></tr>
            <tr><td class="lbl">Context Utilization</td><td class="val">{ctx_util_str}</td></tr>
            <tr><td class="lbl">PII Redacted</td><td class="val">{quality_summary["pii_redacted_count"]}</td></tr>
          </table>
        </div>
        """

        checks_html = ""
        for chk in check_results:
            name = html.escape(chk.name)
            msg = html.escape(chk.message or "")
            score_str = f"{chk.score:.2f}" if chk.score is not None else "—"
            if chk.status == "PASS":
                icon = "✅ PASS"
                color = "#4ade80"
            elif chk.status == "WARN":
                icon = "⚠️ WARN"
                color = "#fbbf24"
            else:
                icon = "❌ FAIL"
                color = "#f87171"
            checks_html += f'<tr><td class="val" style="color:{color};text-align:left;width:110px;">{icon}</td><td class="lbl" style="width:200px;">{name}</td><td class="val" style="width:70px;">{score_str}</td><td class="val" style="text-align:left;white-space:normal;font-family:inherit;">{msg}</td></tr>'

        checks_section = f'<div class="card"><h2>Quality Checks</h2><table class="checks">{checks_html}</table></div>' if checks_html else ""

        suggestions_html = ""
        if suggestions:
            items = ""
            for s in suggestions:
                title = html.escape(getattr(s, "title", "") or "")
                desc = html.escape(getattr(s, "description", "") or "")
                patch_hint = getattr(s, "patch_prompt_snippet", None)
                config_hint = getattr(s, "config_changes", None)
                extra = ""
                if patch_hint:
                    extra += f'<div class="hint">Prompt hint: <code>{html.escape(str(patch_hint))}</code></div>'
                if config_hint:
                    extra += f'<div class="hint">Config hint: <code>{html.escape(str(config_hint))}</code></div>'
                items += f'<li><div class="sug-title">{title}</div><div class="sug-desc">{desc}</div>{extra}</li>'
            suggestions_html = f'<div class="card"><h2>Suggestions</h2><ul class="sugs">{items}</ul></div>'

        rag_section = ""
        rag = t.get("rag") or {}
        if isinstance(rag, dict) and rag:
            import re
            from .models import Trace
            from .checks import run_all_checks

            rag_trace = Trace(**t)
            rag_results, _rag_sugs = run_all_checks(trace=rag_trace, checks=["rag_retrieval", "rag_hallucination"])

            rag_rows = ""
            for rr in rag_results:
                name = html.escape(rr.name)
                msg = html.escape(rr.message or "")
                if rr.status == "PASS":
                    color = "#4ade80"
                elif rr.status == "WARN":
                    color = "#fbbf24"
                else:
                    color = "#f87171"
                rag_rows += f'<tr><td class="lbl">{name}</td><td class="val" style="color:{color};text-align:left;font-family:inherit;">{msg}</td></tr>'

            query = html.escape(str(rag.get("query") or ""))
            retrieved = rag.get("retrieved") or []
            if not isinstance(retrieved, list):
                retrieved = []

            q_words = set(re.findall(r"[a-z0-9]{4,}", (rag.get("query") or "").lower()))
            resp_words = set(re.findall(r"[a-z0-9]{4,}", (t.get("response_text") or "").lower()))

            def _highlight(text: str) -> str:
                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
                scored = []
                for s in sentences:
                    w = set(re.findall(r"[a-z0-9]{4,}", s.lower()))
                    score = len(w & q_words) + 0.5 * len(w & resp_words)
                    scored.append((score, s))
                scored.sort(key=lambda x: x[0], reverse=True)
                top = {s for score, s in scored[:2] if score > 0}
                out = []
                for s in sentences:
                    if s in top:
                        out.append(f"<mark>{html.escape(s)}</mark>")
                    else:
                        out.append(html.escape(s))
                return " ".join(out)

            chunk_rows = ""
            for i, ch in enumerate(retrieved[:5], 1):
                if not isinstance(ch, dict):
                    continue
                cid = html.escape(str(ch.get("id") or ch.get("chunk_id") or ch.get("doc_id") or "—"))
                score = ch.get("score")
                if isinstance(score, (int, float)):
                    score_str = f"{score:.3f}"
                else:
                    score_str = html.escape(str(ch.get("score") or ch.get("relevance") or "—"))
                text = ch.get("text") if isinstance(ch.get("text"), str) else ""
                preview = _highlight(text[:1200]) if text else "—"
                chunk_rows += f"""
                <details class="chunk">
                  <summary><span class="mono">#{i}</span> <span class="mono">{cid}</span> <span class="badge">score {score_str}</span></summary>
                  <div class="chunk-body">{preview}</div>
                </details>
                """

            rag_section = f"""
            <div class="card">
              <h2>RAG Inspector</h2>
              <div class="rag-kv"><span class="lbl">Query</span><span class="val" style="text-align:left;font-family:inherit;">{query or "—"}</span></div>
              <table>{rag_rows}</table>
              <div style="height:.8rem;"></div>
              <div class="rag-kv"><span class="lbl">Top Retrieved Chunks</span></div>
              {chunk_rows or '<div class="val" style="text-align:left;font-family:inherit;">No chunks captured.</div>'}
            </div>
            """
        
        return f"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="UTF-8"><title>View Trace — LLM Debugger</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#0f1117;color:#e2e8f0;padding:2rem 5%; max-width: 1200px; margin: 0 auto;}}
  a.back{{color:#818cf8;font-size:.9rem;text-decoration:none; display: inline-block; margin-bottom: 1.2rem;}}
  a.back:hover{{text-decoration:underline;}}
  .grid {{ display: grid; grid-template-columns: 300px 1fr; gap: 2rem; align-items: start; }}
  @media (max-width: 800px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 1.25rem; margin-bottom: 1.5rem; }}
  .card h2 {{ font-size: .9rem; color: #94a3b8; text-transform: uppercase; letter-spacing: .05em; margin-bottom: 1rem; border-bottom: 1px solid #334155; padding-bottom: .5rem; }}
  
  table {{ width: 100%; border-collapse: collapse; font-size: .85rem; }}
  td.lbl {{ color: #94a3b8; font-weight: 500; width: 40%; padding: .5rem 0; border-bottom: 1px solid #334155; }}
  td.val {{ color: #f8fafc; padding: .5rem 0; border-bottom: 1px solid #334155; text-align: right; font-family: monospace; }}
  
  pre {{ background: #0f1117; padding: 1rem; border-radius: 6px; border: 1px solid #334155; overflow-x: auto; font-family: 'JetBrains Mono', monospace; font-size: .8rem; line-height: 1.5; color: #e2e8f0; white-space: pre-wrap; }}
  table.checks td {{ vertical-align: top; }}
  ul.sugs {{ margin: 0; padding-left: 1.1rem; }}
  ul.sugs li {{ margin: .6rem 0; }}
  .sug-title {{ color: #f8fafc; font-weight: 600; margin-bottom: .2rem; }}
  .sug-desc {{ color: #cbd5e1; }}
  .hint {{ color: #94a3b8; margin-top: .35rem; font-size: .85em; }}
  .hint code {{ color: #c4b5fd; }}
  mark {{ background: rgba(96, 165, 250, 0.25); color: #e2e8f0; padding: 0 .15rem; border-radius: .25rem; }}
  details.chunk {{ border: 1px solid #334155; border-radius: 8px; margin: .5rem 0; overflow: hidden; background: #0f1117; }}
  details.chunk summary {{ cursor: pointer; padding: .6rem .8rem; color: #cbd5e1; list-style: none; display: flex; gap: .6rem; align-items: center; }}
  details.chunk summary::-webkit-details-marker {{ display:none; }}
  details.chunk .chunk-body {{ padding: .8rem; border-top: 1px solid #334155; color: #cbd5e1; line-height: 1.55; }}
  .rag-kv {{ display:flex; gap: 1rem; margin-bottom: .8rem; }}
  .badge {{ background: #1e1b4b; color: #a78bfa; border-radius: 4px; padding: 2px 8px; font-size: .75rem; }}
</style>
</head><body>
<a href="/" class="back">← Back to Dashboard</a>
<h1>Trace {t['trace_id']}</h1>
{err_str}
{checks_section}
{suggestions_html}
<div class="grid">
  <div>
    {quality_stats_section}
    {rag_section}
    <div class="card">
      <h2>Metadata</h2>
      <table>
        <tr><td class="lbl">Model</td><td class="val">{t.get('model_name','?')}</td></tr>
        <tr><td class="lbl">Latency</td><td class="val">{t.get('latency_ms',0):.0f} ms</td></tr>
        <tr><td class="lbl">Cost</td><td class="val">${t.get('cost',0):.5f}</td></tr>
        <tr><td class="lbl">Tokens</td><td class="val">{tokens}</td></tr>
        <tr><td class="lbl">Status</td><td class="val">{'Error' if t.get('error') else 'Success'}</td></tr>
        <tr><td class="lbl">Tags</td><td class="val">{", ".join(t.get("tags",[]))or"—"}</td></tr>
      </table>
    </div>
    <div class="card">
      <h2>Parameters</h2>
      <pre>{params}</pre>
    </div>
  </div>
  <div>
    <div class="card">
      <h2>Prompt / Messages</h2>
      <pre>{prompt_str}</pre>
    </div>
    <div class="card">
      <h2>Response</h2>
      <pre>{response_str}</pre>
    </div>
  </div>
</div>
</body></html>"""

    def build_diff_html(all_traces, id_a, id_b):
        import html
        t1 = _find_trace(all_traces, id_a)
        t2 = _find_trace(all_traces, id_b)
        if not t1 or not t2:
            return "<h2>Trace not found.</h2>"

        def _row(label, va, vb):
            changed = va != vb
            hi = ' style="color:#f87171"' if changed else ''
            return f"<tr><td class='lbl'>{label}</td><td{hi}>{va}</td><td{hi}>{vb}</td></tr>"

        meta_rows = "".join([
            _row("Model",    t1.get("model_name","?"), t2.get("model_name","?")),
            _row("Latency",  f"{t1.get('latency_ms',0):.0f} ms", f"{t2.get('latency_ms',0):.0f} ms"),
            _row("Cost",     f"${t1.get('cost',0):.5f}", f"${t2.get('cost',0):.5f}"),
            _row("Tokens",   str(t1.get("usage",{}).get("total_tokens","—")), str(t2.get("usage",{}).get("total_tokens","—"))),
            _row("Tags",     ", ".join(t1.get("tags",[]))or"—", ", ".join(t2.get("tags",[]))or"—"),
            _row("Error",    t1.get("error") or"None", t2.get("error") or"None"),
            _row("PII",      ", ".join(t1.get("pii_redacted",[]))or"—", ", ".join(t2.get("pii_redacted",[]))or"—"),
        ])
        
        id_a_s, id_b_s = t1["trace_id"][:8], t2["trace_id"][:8]
        p_a = html.escape(_prompt(t1))
        p_b = html.escape(_prompt(t2))
        r_a = html.escape(t1.get("response_text") or "*(No response)*")
        r_b = html.escape(t2.get("response_text") or "*(No response)*")

        return f"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="UTF-8"><title>Compare — LLM Debugger</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#0f1117;color:#e2e8f0;padding:2rem 5%; max-width: 1400px; margin: 0 auto;}}
  h1{{color:#a78bfa;font-size:1.6rem;margin-bottom:1.5rem}}
  a{{color:#818cf8;font-size:.9rem;text-decoration:none; display: inline-block; margin-bottom: 1.5rem;}}
  a:hover {{text-decoration:underline;}}
  h2{{color:#94a3b8;font-size:1rem;margin:1.5rem 0 .5rem; text-transform: uppercase; letter-spacing: .05em; border-bottom: 1px solid #334155; padding-bottom: .4rem;}}
  table{{width:100%;border-collapse:collapse;font-size:.85rem;margin-bottom:1.5rem; background: #1e293b; border-radius: 8px; overflow: hidden; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1);}}
  th{{background:#0f1117;padding:12px 16px;text-align:left;font-size:.75rem;text-transform:uppercase;color:#64748b; border-bottom: 1px solid #334155;}}
  td{{padding:10px 16px;border-bottom:1px solid #334155}}
  .lbl{{color:#94a3b8;font-weight:600;width:150px}}
  
  .compare-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 2rem; align-items: start; }}
  @media (max-width: 900px) {{ .compare-grid {{ grid-template-columns: 1fr; }} }}
  
  pre.code-block{{background:#0d1117;border:1px solid #334155;border-radius:8px;padding:1.25rem;overflow-x:auto;font-family:'JetBrains Mono', monospace;font-size:.8rem;line-height:1.6; box-shadow: inset 0 2px 4px 0 rgba(0,0,0,0.06);white-space: pre-wrap; word-wrap: break-word;}}
</style>
</head><body>
<a href="/">← Back to Dashboard</a>
<h1>🔀 Trace Compare: <code>{id_a_s}</code> vs <code>{id_b_s}</code></h1>

<h2>📊 Metadata Comparison</h2>
<table><thead><tr><th>Field</th><th>Trace A ({id_a_s})</th><th>Trace B ({id_b_s})</th></tr></thead>
<tbody>{meta_rows}</tbody></table>

<div class="compare-grid">
  <pre class="code-block" style="border-color: #8b5cf6;">### 📝 PROMPT ###
{p_a}

### 💬 RESPONSE ###
{r_a}</pre>
  
  <pre class="code-block" style="border-color: #4ade80;">### 📝 PROMPT ###
{p_b}

### 💬 RESPONSE ###
{r_b}</pre>
</div>
</body></html>"""

    all_traces = _load_traces()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/diff":
                params = urllib.parse.parse_qs(parsed.query)
                id_a = params.get("a", [""])[0]
                id_b = params.get("b", [""])[0]
                body = build_diff_html(all_traces, id_a, id_b).encode("utf-8")
            elif parsed.path == "/view":
                params = urllib.parse.parse_qs(parsed.query)
                trace_id = params.get("id", [""])[0]
                body = build_view_html(all_traces, trace_id).encode("utf-8")
            else:
                body = build_main_html(all_traces).encode("utf-8")
                
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    url = f"http://localhost:{port}"
    print(f"\n🚀 LLM Debugger Dashboard → {url}")
    print(f"   {len(all_traces)} traces loaded. Ctrl+C to stop.\n")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    with http.server.HTTPServer(("", port), Handler) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nDashboard stopped.")



def main():
    parser = argparse.ArgumentParser(description="llm-debugger CLI")
    subparsers = parser.add_subparsers(dest="command")

    # replay command
    replay_p = subparsers.add_parser("replay", help="Replay a saved trace by UUID")
    replay_p.add_argument("trace_id", help="UUID of the trace to replay")
    replay_p.add_argument("--model", type=str, help="Override the model used in the replay")

    # serve command
    serve_p = subparsers.add_parser("serve", help="Launch local web dashboard of saved traces")
    serve_p.add_argument("--port", type=int, default=7777, help="Port to serve on (default: 7777)")

    # list command
    subparsers.add_parser("list", help="List all saved traces with their IDs")

    # diff command
    diff_p = subparsers.add_parser("diff", help="Diff two saved traces side-by-side")
    diff_p.add_argument("trace_a", help="UUID (or prefix) of the first trace")
    diff_p.add_argument("trace_b", help="UUID (or prefix) of the second trace")

    args = parser.parse_args()

    if args.command == "replay":
        cmd_replay(args)
    elif args.command == "serve":
        cmd_serve(args)
    elif args.command == "diff":
        cmd_diff(args)
    elif args.command == "list":
        cmd_list(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
