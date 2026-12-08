import os
import sys
import subprocess
import sqlite3
import platform

# Suporta UTF-8 no Windows (para emojis e caracteres especiais)
if platform.system() == "Windows":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Descobre o sistema operacional
IS_WINDOWS = platform.system() == "Windows"

def run_command(command_list):
    """Executa um comando passando uma lista (evita problemas com barras e espaços)"""
    try:
        # check=True faz o Python parar se o comando falhar
        subprocess.run(command_list, check=True)
    except subprocess.CalledProcessError:
        print(f"\n[ERROR] Erro ao executar o comando: {' '.join(command_list)}")
        sys.exit(1)

def main():
    print("====================================================")
    print(" Iniciando Build Local: Aufredo Coffee Smart Retail")
    print("====================================================")

    # 1. Cria o ambiente virtual
    print("\n[1/4] Criando ambiente virtual (.venv)...")
    if not os.path.exists(".venv"):
        # Usa sys.executable para pegar o Python que está rodando o script
        run_command([sys.executable, "-m", "venv", ".venv"])
    else:
        print("Ambiente virtual ja existe. Pulando criacao.")

    # 2. Define os caminhos corretos do Python e Pip dentro do .venv
    if IS_WINDOWS:
        python_venv = os.path.join(".venv", "Scripts", "python.exe")
    else:
        python_venv = os.path.join(".venv", "bin", "python")

    # 3. Instala as dependências
    print("\n[2/4] Atualizando pip e instalando dependencias (requirements.txt)...")
    run_command([python_venv, "-m", "pip", "install", "--upgrade", "pip"])
    run_command([python_venv, "-m", "pip", "install", "-r", "requirements.txt"])

    # 4. Carga do banco de dados
    print("\n[3/4] Criando banco coffee_sales.db e carregando dados...")
    os.makedirs(os.path.join("data", "local_db"), exist_ok=True)
    
    script_temp = "temp_load_data.py"
    with open(script_temp, "w", encoding="utf-8", newline="") as f:
        f.write("""
import os
import sqlite3
import sys

db_path = os.path.join('data', 'local_db', 'coffee_sales.db')

try:
    from src.data_loader import load_real_data
    conn = sqlite3.connect(db_path)
    
    print('[*] Carregando index_1.csv...')
    df1 = load_real_data('index_1')
    if not df1.empty:
        df1.to_sql('vendas_index_1', conn, if_exists='replace', index=False)
        print('[OK] index_1 carregado!')
    
    print('[*] Carregando index_2.csv...')
    df2 = load_real_data('index_2')
    if not df2.empty:
        df2.to_sql('vendas_index_2', conn, if_exists='replace', index=False)
        print('[OK] index_2 carregado!')
    
    conn.close()
    print('[OK] Banco de dados criado e populado com sucesso!')
except Exception as e:
    print(f'[ERROR] Erro ao carregar dados: {e}')
    sys.exit(1)
""")
    
    run_command([python_venv, script_temp])
    os.remove(script_temp)

    # 5. Executa os testes
    print("\n[4/4] Executando testes automatizados (pytest)...")
    result = subprocess.run([python_venv, "-m", "pytest", "tests/", "-v"])
    
    if result.returncode == 0:
        print("\n[OK] Todos os testes passaram com sucesso!")
    else:
        print("\n[WARNING] Atencao: Alguns testes falharam. Verifique o log acima.")

    # 6. Finalização
    print("\n====================================================")
    print(" [DONE] Build concluido!")
    print("====================================================")
    print("Para iniciar a aplicacao web, execute o comando abaixo:")
    if IS_WINDOWS:
        print("  .\\.venv\\Scripts\\activate")
    else:
        print("  source .venv/bin/activate")
    print("  streamlit run app/main.py")
    print("====================================================")

if __name__ == "__main__":
    main()