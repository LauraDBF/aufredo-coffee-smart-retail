#!/usr/bin/env python
"""
Script para executar a aplicacao Streamlit com o ambiente virtual ativado.
Funciona em Windows, Linux e macOS.
"""
import os
import sys
import subprocess
import platform

# Descobre o sistema operacional
IS_WINDOWS = platform.system() == "Windows"

def run_streamlit():
    """Executa o Streamlit usando o Python do ambiente virtual"""
    
    # Define o caminho do Python no venv
    if IS_WINDOWS:
        python_venv = os.path.join(".venv", "Scripts", "python.exe")
    else:
        python_venv = os.path.join(".venv", "bin", "python")
    
    # Verifica se o venv existe
    if not os.path.exists(python_venv):
        print("[ERROR] Ambiente virtual nao encontrado em .venv/")
        print("[ERROR] Execute 'python build_local.py' primeiro para criar o ambiente.")
        sys.exit(1)
    
    print("====================================================")
    print(" Iniciando aplicacao Aufredo Coffee Smart Retail")
    print("====================================================")
    print(f"\nUsando Python do venv: {python_venv}\n")
    
    # Executa streamlit usando o Python do venv
    try:
        subprocess.run([python_venv, "-m", "streamlit", "run", "app/main.py"], check=False)
    except KeyboardInterrupt:
        print("\n\n[INFO] Aplicacao encerrada pelo usuario.")
        sys.exit(0)

if __name__ == "__main__":
    run_streamlit()
