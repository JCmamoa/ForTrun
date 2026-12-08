"""
Orquestrador único do projeto NovaPay Brasil Analytics.
Executa ponta a ponta:
  1. Geração da base simulada e bancos DuckDB / SQLite (src/01_generate_data.py)
  2. Queries SQL + Modelos Estatísticos/Risco + Otimização de Marketing (src/02_run_sql_and_models.py)
  3. Gráficos executivos PNG + Dashboard HTML interativo (src/03_build_visuals.py)
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    ROOT / "src" / "01_generate_data.py",
    ROOT / "src" / "02_run_sql_and_models.py",
    ROOT / "src" / "03_build_visuals.py",
]


def main() -> None:
    for script in SCRIPTS:
        print(f"\n{'=' * 72}")
        print(f"Executando: {script.relative_to(ROOT)}")
        print(f"{'=' * 72}")
        res = subprocess.run([sys.executable, str(script)], check=False)
        if res.returncode != 0:
            sys.exit(res.returncode)
    print("\nPipeline completo finalizado com sucesso!")


if __name__ == "__main__":
    main()
