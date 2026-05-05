#!/usr/bin/env python3
"""
Export Python files as formatted RTF for Word with syntax highlighting.
The RTF can be directly pasted into Word and will retain formatting.
"""

from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import RtfFormatter
import sys

def export_python_to_rtf(input_file, output_file=None):
    """
    Convert a Python file to RTF with syntax highlighting.
    
    Args:
        input_file: Path to Python file
        output_file: Path to save RTF (defaults to input_file.rtf)
    """
    if output_file is None:
        output_file = input_file.replace(".py", ".rtf")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        code = f.read()
    
    lexer = PythonLexer()
    formatter = RtfFormatter(style='monokai')  # Use monokai for dark theme
    rtf_output = highlight(code, lexer, formatter)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(rtf_output)
    
    print(f"✓ Exported to: {output_file}")
    print(f"  Size: {len(code):,} bytes of code")
    print(f"\nNext steps:")
    print(f"  1. Open {output_file} with a text editor")
    print(f"  2. Select all (Ctrl+A) and copy (Ctrl+C)")
    print(f"  3. Paste into Word (Ctrl+V) - formatting will be preserved!")
    
    return output_file

def export_python_to_html(input_file, output_file=None):
    """
    Convert a Python file to HTML with syntax highlighting.
    Can be opened in Word as well.
    """
    if output_file is None:
        output_file = input_file.replace(".py", ".html")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        code = f.read()
    
    lexer = PythonLexer()
    formatter = pygments.formatters.HtmlFormatter(style='monokai', full=True, linenos=True)
    html_output = highlight(code, lexer, formatter)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(html_output)
    
    print(f"✓ Exported to: {output_file}")
    print(f"  You can:")
    print(f"  - Open it in your browser and copy-paste into Word")
    print(f"  - Open it directly in Word")
    
    return output_file

if __name__ == "__main__":
    import argparse
    from pathlib import Path
    
    parser = argparse.ArgumentParser(description="Export Python code for Word formatting")
    parser.add_argument("file", help="Python file to export")
    parser.add_argument("--format", choices=["rtf", "html"], default="rtf",
                       help="Output format (default: rtf)")
    parser.add_argument("--output", "-o", help="Output file (optional)")
    
    args = parser.parse_args()
    
    if not Path(args.file).exists():
        print(f"Error: File not found: {args.file}")
        sys.exit(1)
    
    if args.format == "rtf":
        export_python_to_rtf(args.file, args.output)
    else:
        import pygments.formatters
        export_python_to_html(args.file, args.output)
