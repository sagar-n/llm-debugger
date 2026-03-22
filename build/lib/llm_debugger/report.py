from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from .models import Report

console = Console()

def print_cli_report(report: Report, debug_name: str = ""):
    trace = report.trace
    trace_label = f" (trace_id={trace.trace_id})"
    if debug_name:
        trace_label = f" (name={debug_name}, trace_id={trace.trace_id})"
        
    title_str = f"llm-debugger report{trace_label}"
    
    usage_str = ""
    if trace.usage:
        prompt_tok = trace.usage.get("prompt_tokens", 0)
        comp_tok = trace.usage.get("completion_tokens", 0)
        tot_tok = trace.usage.get("total_tokens", prompt_tok + comp_tok)
        usage_str = f" | Tokens: {tot_tok} (prompt {prompt_tok}, completion {comp_tok})"
        
    tags_str = f" | Tags: {', '.join(trace.tags)}" if trace.tags else ""
    cost_str = f" | Cost: ${trace.cost:.5f}" if getattr(trace, "cost", 0.0) > 0 else ""
    
    # Latency percentile suffix
    perc_str = ""
    if report.latency_p50 is not None:
        perc_str = f" | P50: {report.latency_p50:.0f}ms P95: {report.latency_p95:.0f}ms"
    
    header_text = Text.from_markup(
        f"Model: [bold cyan]{trace.model_name}[/bold cyan] | Latency: [bold yellow]{trace.latency_ms:.0f} ms[/bold yellow]"
        f"{usage_str}{cost_str}{perc_str}{tags_str}"
    )
    
    rag_checks = [c for c in report.checks if c.name.startswith("rag_")]
    general_checks = [c for c in report.checks if not c.name.startswith("rag_")]
    
    def _build_table(checks, title=None):
        t = Table(show_header=True, header_style="bold magenta", expand=True, title=title)
        t.add_column("Status", justify="center", width=12)
        t.add_column("Check Name", style="cyan")
        t.add_column("Score", justify="right", width=6)
        t.add_column("Message")
        
        if not checks:
            t.add_row("-", "No checks run", "-", "-")
        else:
            for check in checks:
                if check.status == "PASS":
                    status_str = "[bold green]PASS ✅[/bold green]"
                elif check.status == "WARN":
                    status_str = "[bold yellow]WARN ⚠️ [/bold yellow]"
                else:
                    status_str = "[bold red]FAIL ❌[/bold red]"
                    
                score_str = f"{check.score:.2f}" if check.score is not None else "-"
                t.add_row(status_str, check.name, score_str, check.message)
        return t
            
    sug_text = Text()
    if report.suggestions:
        sug_text.append("\nSuggestions:\n", style="bold underline")
        for idx, sug in enumerate(report.suggestions, 1):
            sug_text.append(f"\n  {idx}. {sug.title}: ", style="bold")
            sug_text.append(sug.description)
            if sug.patch_prompt_snippet:
                sug_text.append(f"\n     Prompt hint: ", style="dim")
                sug_text.append(f'"{sug.patch_prompt_snippet}"', style="green")
            if sug.config_changes:
                sug_text.append(f"\n     Config hint: ", style="dim")
                sug_text.append(f"{sug.config_changes}", style="yellow")
                
    console.print()
    console.print(Panel(header_text, title=f"[bold blue]{title_str}[/bold blue]", border_style="blue"))
    if general_checks or not rag_checks:
        console.print(_build_table(general_checks, title="[bold cyan]General Analysis[/bold cyan]"))
    if rag_checks:
        console.print(_build_table(rag_checks, title="[bold cyan]RAG Evaluation Metrics[/bold cyan]"))
    if report.suggestions:
        console.print(sug_text)
    console.print()
