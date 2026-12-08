"""Terminal output helpers."""
from rich.console import Console

console = Console()


def section_header(title: str, color: str = 'cyan') -> None:
    console.print(f"\n[bold {color}]{('_' * 60)}[/bold {color}]")
    console.print(f"[bold {color}]  {title} [/bold {color}]")
    console.print(f"\n[bold {color}]{('_' * 60)}[/bold {color}]")
