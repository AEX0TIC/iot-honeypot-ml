#!/usr/bin/env python3
"""
Export Python files as VS Code-styled HTML/RTF for Word.
Matches VS Code's Dark+ theme appearance while maintaining formatting.
"""

from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import HtmlFormatter
from pygments.style import Style
from pygments.token import Token
import sys
from pathlib import Path

# VS Code Dark+ theme colors
class VsCodeDarkStyle(Style):
    """VS Code Dark+ theme approximation"""
    background_color = "#1e1e1e"
    highlight_color = "#264f78"
    
    styles = {
        Token: '#d4d4d4',
        Token.Comment: 'italic #6a9955',
        Token.Keyword: '#569cd6 bold',
        Token.Name: '#9cdcfe',
        Token.Name.Class: '#4ec9b0',
        Token.Name.Function: '#dcdcaa',
        Token.String: '#ce9178',
        Token.Number: '#b5cea8',
        Token.Operator: '#d4d4d4',
        Token.Punctuation: '#d4d4d4',
        Token.Whitespace: '',
        Token.Text: '#d4d4d4',
    }

def export_to_vscode_html(input_file, output_file=None):
    """
    Export Python file as HTML with VS Code Dark+ theme styling.
    Perfect for copying into Word with formatting preserved.
    """
    if output_file is None:
        output_file = input_file.replace(".py", "_vscode.html")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        code = f.read()
    
    lexer = PythonLexer()
    
    # Create HTML with VS Code styling
    html_template = """<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <style>
        * {{
            margin: 0;
            padding: 0;
        }}
        body {{
            background-color: #1e1e1e;
            color: #d4d4d4;
            font-family: 'Consolas', 'Monaco', 'Courier New', monospace;
            font-size: 14px;
            line-height: 1.6;
            padding: 20px;
            overflow-x: auto;
        }}
        .code-container {{
            background-color: #1e1e1e;
            border: 1px solid #3e3e42;
            padding: 15px;
            border-radius: 4px;
        }}
        pre {{
            font-family: 'Consolas', 'Monaco', 'Courier New', monospace;
            white-space: pre;
            word-wrap: break-word;
        }}
        code {{
            font-family: 'Consolas', 'Monaco', 'Courier New', monospace;
        }}
        
        /* Token colors - VS Code Dark+ theme */
        .k {{ color: #569cd6; font-weight: bold; }}            /* Keyword */
        .n {{ color: #9cdcfe; }}                               /* Name */
        .nc {{ color: #4ec9b0; }}                              /* Class */
        .nf {{ color: #dcdcaa; }}                              /* Function */
        .s {{ color: #ce9178; }}                               /* String */
        .nb {{ color: #9cdcfe; }}                              /* Built-in */
        .m {{ color: #b5cea8; }}                               /* Number */
        .o {{ color: #d4d4d4; }}                               /* Operator */
        .p {{ color: #d4d4d4; }}                               /* Punctuation */
        .c {{ color: #6a9955; font-style: italic; }}           /* Comment */
        .c1 {{ color: #6a9955; font-style: italic; }}          /* Single-line comment */
        .cm {{ color: #6a9955; font-style: italic; }}          /* Multi-line comment */
        .sa {{ color: #ce9178; }}                              /* String attribute */
        .dl {{ color: #ce9178; }}                              /* String delimiter */
        .w {{ color: #d4d4d4; }}                               /* Whitespace */
        
        .lineno {{
            color: #858585;
            background-color: #252526;
            padding: 0 10px;
            user-select: none;
            display: inline-block;
            width: 3em;
            text-align: right;
            margin-right: 10px;
            border-right: 1px solid #3e3e42;
        }}
        
        .line {{
            display: flex;
        }}
        
        .line-content {{
            flex: 1;
            padding-left: 5px;
        }}
    </style>
</head>
<body>
    <div class="code-container">
        <pre id="code">{}</pre>
    </div>
    
    <script>
        // Make the code selectable and copyable
        document.getElementById('code').style.userSelect = 'text';
        document.addEventListener('copy', function(e) {{
            // Preserve formatting when copied
            e.clipboardData.setData('text/html', document.querySelector('pre').innerHTML);
        }});
    </script>
</body>
</html>"""
    
    # Use Pygments to generate highlighted code
    formatter = HtmlFormatter(
        style=VsCodeDarkStyle,
        full=False,
        linenos=False,
        noclasses=False,
        nowrap=False
    )
    highlighted_code = highlight(code, lexer, formatter)
    
    # Wrap in our custom template
    html_content = html_template.format(highlighted_code)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"✓ VS Code-styled HTML created: {output_file}")
    print(f"  Size: {len(code):,} bytes of code")
    print(f"\n📋 How to copy to Word:")
    print(f"  1. Open: {output_file}")
    print(f"  2. Ctrl+A (select all code in the page)")
    print(f"  3. Ctrl+C (copy)")
    print(f"  4. Go to Word → Paste Special → Paste (to get formatting)")
    print(f"\nOR:")
    print(f"  1. Open {output_file} in your default browser")
    print(f"  2. Ctrl+A → Ctrl+C (copy)")
    print(f"  3. Paste into Word")
    
    return output_file

def export_to_rich_rtf(input_file, output_file=None):
    """
    Alternative: Export as RTF with VS Code colors.
    Can be opened directly in Word.
    """
    if output_file is None:
        output_file = input_file.replace(".py", "_vscode.rtf")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        code = f.read()
    
    lexer = PythonLexer()
    
    # Use Pygments RTF formatter with custom style
    from pygments.formatters import RtfFormatter
    formatter = RtfFormatter(style='vs')  # VS theme is close to VS Code
    rtf_output = highlight(code, lexer, formatter)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(rtf_output)
    
    print(f"✓ VS Code-styled RTF created: {output_file}")
    print(f"  Size: {len(code):,} bytes of code")
    print(f"\n📋 How to use in Word:")
    print(f"  1. Right-click {output_file} → Open With → Word")
    print(f"  2. OR: Open in Notepad → Ctrl+A → Ctrl+C → Paste in Word")
    
    return output_file

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Export Python code as VS Code-styled formatting for Word")
    parser.add_argument("file", help="Python file to export")
    parser.add_argument("--format", choices=["html", "rtf"], default="html",
                       help="Output format (default: html)")
    parser.add_argument("--output", "-o", help="Output file (optional)")
    
    args = parser.parse_args()
    
    if not Path(args.file).exists():
        print(f"Error: File not found: {args.file}")
        sys.exit(1)
    
    if args.format == "html":
        export_to_vscode_html(args.file, args.output)
    else:
        export_to_rich_rtf(args.file, args.output)
