"""
Script de análise para o projeto "Jogo da Velha".
Testa TODOS os cenários de combinação de algoritmos:
1. Minimax vs Minimax
2. Minimax vs Poda Alfa-Beta
3. Poda Alfa-Beta vs Poda Alfa-Beta
4. Poda Alfa-Beta vs Minimax
"""

from typing import List, Optional, Dict, Any, Tuple
import time
import random
import statistics
from collections import defaultdict
import numpy as np

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter

from game import (
    Board,
    new_board,
    available_moves,
    make_move,
    undo_move,
    check_winner,
    is_full,
    display,
    game_result,
)

# ---------------------
# Versões instrumentadas dos algoritmos
# ---------------------

def evaluate_local(board: Board, player: str) -> int:
    """Avaliação simples: +1 vitória, -1 derrota, 0 empate."""
    winner = check_winner(board)
    if winner == player:
        return 1
    elif winner is not None:
        return -1
    return 0

def minimax_count(
    board: Board,
    current_player: str,
    maximizing_player: str,
    counters: Dict[str, int],
    depth: int = 0,
) -> int:
    """Minimax com contagem de nós."""
    counters["nodes"] += 1

    winner = check_winner(board)
    if winner is not None:
        return evaluate_local(board, maximizing_player) * (10 - depth)

    if is_full(board):
        return 0

    opponent = "O" if current_player == "X" else "X"

    if current_player == maximizing_player:
        best = -float("inf")
        for m in available_moves(board):
            make_move(board, m, current_player)
            score = minimax_count(board, opponent, maximizing_player, counters, depth + 1)
            undo_move(board, m)
            if score > best:
                best = score
        return best
    else:
        best = float("inf")
        for m in available_moves(board):
            make_move(board, m, current_player)
            score = minimax_count(board, opponent, maximizing_player, counters, depth + 1)
            undo_move(board, m)
            if score < best:
                best = score
        return best

def minimax_ab_count(
    board: Board,
    current_player: str,
    maximizing_player: str,
    alpha: float,
    beta: float,
    counters: Dict[str, int],
    depth: int = 0,
) -> int:
    """Minimax com poda alfa-beta e contagem de nós."""
    counters["nodes"] += 1

    winner = check_winner(board)
    if winner is not None:
        return evaluate_local(board, maximizing_player) * (10 - depth)

    if is_full(board):
        return 0

    opponent = "O" if current_player == "X" else "X"

    if current_player == maximizing_player:
        value = -float("inf")
        for m in available_moves(board):
            make_move(board, m, current_player)
            value = max(
                value,
                minimax_ab_count(
                    board, opponent, maximizing_player, alpha, beta, counters, depth + 1
                ),
            )
            undo_move(board, m)
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return value
    else:
        value = float("inf")
        for m in available_moves(board):
            make_move(board, m, current_player)
            value = min(
                value,
                minimax_ab_count(
                    board, opponent, maximizing_player, alpha, beta, counters, depth + 1
                ),
            )
            undo_move(board, m)
            beta = min(beta, value)
            if beta <= alpha:
                break
        return value

def get_move_for_player(
    board: Board,
    player: str,
    algorithm: str,
    counters: Dict[str, int]
) -> Tuple[Optional[int], Dict[str, int], float]:
    """Obtém a melhor jogada para um jogador usando o algoritmo especificado."""
    moves = available_moves(board)
    if not moves:
        return None, counters, 0.0

    start = time.perf_counter()
    
    if algorithm == "random":
        # Jogada aleatória (para humano simulado)
        move = random.choice(moves)
        elapsed = time.perf_counter() - start
        return move, {"nodes": 0, "time": elapsed}, elapsed
    
    best_score = -float("inf")
    best_move: Optional[int] = None
    alpha = -float("inf")
    beta = float("inf")
    opponent = "O" if player == "X" else "X"
    
    for m in moves:
        make_move(board, m, player)
        
        if algorithm == "minimax":
            score = minimax_count(board, opponent, player, counters, depth=0)
        else:  # alphabeta
            score = minimax_ab_count(board, opponent, player, alpha, beta, counters, depth=0)
        
        undo_move(board, m)
        
        if score > best_score:
            best_score = score
            best_move = m
        
        if algorithm == "alphabeta":
            alpha = max(alpha, best_score)

    elapsed = time.perf_counter() - start
    return best_move, counters, elapsed

# ---------------------
# Funções para testar diferentes combinações
# ---------------------

def simulate_game_with_algorithms(
    x_algorithm: str,  # "minimax", "alphabeta", ou "random"
    o_algorithm: str,  # "minimax", "alphabeta", ou "random"
    seed: Optional[int] = None
) -> Dict[str, Any]:
    """Simula um jogo entre dois algoritmos."""
    if seed is not None:
        random.seed(seed)

    board = new_board()
    current_player = "X"
    
    per_move_records = []
    total_nodes_x = 0
    total_nodes_o = 0
    total_time_x = 0.0
    total_time_o = 0.0

    while True:
        result = game_result(board)
        if result is not None:
            break

        # Determinar qual algoritmo usar
        if current_player == "X":
            algorithm = x_algorithm
            move, counters, elapsed = get_move_for_player(board, "X", algorithm, {"nodes": 0})
            total_nodes_x += counters["nodes"]
            total_time_x += elapsed
        else:
            algorithm = o_algorithm
            move, counters, elapsed = get_move_for_player(board, "O", algorithm, {"nodes": 0})
            total_nodes_o += counters["nodes"]
            total_time_o += elapsed

        if move is None:
            break

        make_move(board, move, current_player)

        per_move_records.append({
            "player": current_player,
            "algorithm": algorithm,
            "move": move,
            "nodes": counters["nodes"],
            "time": elapsed,
            "remaining": len(available_moves(board)),
        })

        current_player = "O" if current_player == "X" else "X"

    final_result = game_result(board)
    moves_played = sum(1 for _ in [c for c in board if c != " "])

    return {
        "per_move": per_move_records,
        "result": final_result,
        "x_algorithm": x_algorithm,
        "o_algorithm": o_algorithm,
        "total_nodes_x": total_nodes_x,
        "total_nodes_o": total_nodes_o,
        "total_time_x": total_time_x,
        "total_time_o": total_time_o,
        "moves_played": moves_played,
    }

def test_all_scenarios(
    num_games_per_scenario: int = 50,
    seed: int = 42
) -> pd.DataFrame:
    """Testa TODOS os cenários de combinação."""
    random.seed(seed)
    
    # Definir todos os cenários a testar
    scenarios = [
        ("minimax", "minimax", "Minimax vs Minimax"),
        ("minimax", "alphabeta", "Minimax vs Poda"),
        ("alphabeta", "minimax", "Poda vs Minimax"),
        ("alphabeta", "alphabeta", "Poda vs Poda"),
    ]
    
    rows = []
    
    for x_alg, o_alg, scenario_name in scenarios:
        print(f"Testando cenário: {scenario_name}")
        
        for game_i in range(num_games_per_scenario):
            # Alterna quem começa para balancear
            if game_i % 2 == 0:
                # Jogo normal: X começa
                data = simulate_game_with_algorithms(
                    x_alg, o_alg, 
                    seed=random.randint(0, 10_000_000)
                )
            else:
                # Inverte para balancear: O começa
                # Simulamos invertendo os papéis
                temp_data = simulate_game_with_algorithms(
                    o_alg, x_alg,
                    seed=random.randint(0, 10_000_000)
                )
                # Ajusta os dados para refletir a inversão
                data = {
                    "per_move": temp_data["per_move"],
                    "result": temp_data["result"],
                    "x_algorithm": x_alg,
                    "o_algorithm": o_alg,
                    "total_nodes_x": temp_data["total_nodes_o"],
                    "total_nodes_o": temp_data["total_nodes_x"],
                    "total_time_x": temp_data["total_time_o"],
                    "total_time_o": temp_data["total_time_x"],
                    "moves_played": temp_data["moves_played"],
                }
            
            # Processa cada jogada
            for idx, m in enumerate(data["per_move"]):
                rows.append({
                    "scenario": scenario_name,
                    "x_algorithm": x_alg,
                    "o_algorithm": o_alg,
                    "game": game_i,
                    "move_index": idx,
                    "player": m["player"],
                    "algorithm": m["algorithm"],
                    "move": m["move"],
                    "nodes": m["nodes"],
                    "time": m["time"],
                    "remaining": m["remaining"],
                    "game_result": data["result"],
                    "total_nodes_x": data["total_nodes_x"],
                    "total_nodes_o": data["total_nodes_o"],
                    "total_time_x": data["total_time_x"],
                    "total_time_o": data["total_time_o"],
                    "moves_played": data["moves_played"],
                })
    
    return pd.DataFrame(rows)

# ---------------------
# Análise e Gráficos para todos os cenários
# ---------------------

def analyze_all_scenarios(df: pd.DataFrame, out_prefix: str = "analysis_all") -> None:
    """Analisa todos os cenários e gera gráficos comparativos."""
    
    # Configurar estilo
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    
    # Filtrar apenas jogadas da IA (não aleatórias)
    ia_moves = df[df["algorithm"] != "random"].copy()
    
    if ia_moves.empty:
        print("Nenhuma jogada da IA registrada.")
        return
    
    # Configurações
    colors = {
        'Minimax vs Minimax': '#3498db',
        'Minimax vs Poda': '#2ecc71',
        'Poda vs Minimax': '#e74c3c',
        'Poda vs Poda': '#f39c12'
    }
    
    scenarios = ['Minimax vs Minimax', 'Minimax vs Poda', 'Poda vs Minimax', 'Poda vs Poda']
    
    # --- GRÁFICO 1: Nós Expandidos por Cenário ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, scenario in enumerate(scenarios):
        if idx >= len(axes):
            break
            
        scenario_data = ia_moves[ia_moves['scenario'] == scenario]
        if not scenario_data.empty:
            # Boxplot de nós por jogada
            nodes_data = scenario_data['nodes'].dropna()
            if len(nodes_data) > 0:
                ax = axes[idx]
                bp = ax.boxplot(nodes_data, patch_artist=True)
                bp['boxes'][0].set_facecolor(colors.get(scenario, '#95a5a6'))
                bp['boxes'][0].set_alpha(0.7)
                
                ax.set_title(scenario, fontsize=12, fontweight='bold')
                ax.set_ylabel('Nós por Jogada', fontsize=10)
                ax.grid(True, alpha=0.3, axis='y')
                
                # Adicionar estatísticas
                stats_text = f"Média: {nodes_data.mean():.0f}\nMediana: {nodes_data.median():.0f}"
                ax.text(0.95, 0.95, stats_text, transform=ax.transAxes,
                       fontsize=9, verticalalignment='top',
                       horizontalalignment='right',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle('Nós Expandidos por Jogada em Cada Cenário', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_nodes_by_scenario.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # --- GRÁFICO 2: Comparação de Desempenho Global ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Nós totais por cenário
    scenario_stats = []
    for scenario in scenarios:
        scenario_data = ia_moves[ia_moves['scenario'] == scenario]
        if not scenario_data.empty:
            # Nós totais médios por jogo
            if 'game' in scenario_data.columns:
                total_nodes = scenario_data.groupby('game')['nodes'].sum().mean()
            else:
                total_nodes = scenario_data['nodes'].mean()
            
            # Tempo total médio por jogo
            if 'game' in scenario_data.columns:
                total_time = scenario_data.groupby('game')['time'].sum().mean()
            else:
                total_time = scenario_data['time'].mean()
            
            scenario_stats.append({
                'Cenário': scenario,
                'Nós Médios': total_nodes,
                'Tempo Médio (s)': total_time
            })
    
    if scenario_stats:
        stats_df = pd.DataFrame(scenario_stats)
        
        # Plot 1: Nós médios
        bars1 = ax1.bar(stats_df['Cenário'], stats_df['Nós Médios'],
                       color=[colors.get(scenario, '#95a5a6') for scenario in stats_df['Cenário']],
                       alpha=0.8)
        ax1.set_ylabel('Nós Expandidos (Média)', fontsize=12, fontweight='bold')
        ax1.set_title('Nós Expandidos por Cenário', fontsize=13, fontweight='bold')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(True, alpha=0.3, axis='y')
        
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.0f}', ha='center', va='bottom', fontsize=10)
        
        # Plot 2: Tempo médio
        bars2 = ax2.bar(stats_df['Cenário'], stats_df['Tempo Médio (s)'],
                       color=[colors.get(scenario, '#95a5a6') for scenario in stats_df['Cenário']],
                       alpha=0.8)
        ax2.set_ylabel('Tempo (s) - Média', fontsize=12, fontweight='bold')
        ax2.set_title('Tempo de Processamento por Cenário', fontsize=13, fontweight='bold')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3, axis='y')
        
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}s', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_performance_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # --- GRÁFICO 3: Eficiência Relativa ---
    if len(scenario_stats) >= 2:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Calcular eficiência relativa
        base_scenario = scenario_stats[0]  # Minimax vs Minimax como base
        efficiency_data = []
        
        for stat in scenario_stats:
            if stat['Cenário'] != base_scenario['Cenário']:
                nodes_ratio = (base_scenario['Nós Médios'] - stat['Nós Médios']) / base_scenario['Nós Médios'] * 100
                time_ratio = (base_scenario['Tempo Médio (s)'] - stat['Tempo Médio (s)']) / base_scenario['Tempo Médio (s)'] * 100
                
                efficiency_data.append({
                    'Cenário': stat['Cenário'],
                    'Redução de Nós (%)': nodes_ratio,
                    'Redução de Tempo (%)': time_ratio
                })
        
        if efficiency_data:
            eff_df = pd.DataFrame(efficiency_data)
            
            x = np.arange(len(eff_df))
            width = 0.35
            
            bars1 = ax.bar(x - width/2, eff_df['Redução de Nós (%)'], width,
                          label='Redução de Nós', color='#3498db', alpha=0.8)
            bars2 = ax.bar(x + width/2, eff_df['Redução de Tempo (%)'], width,
                          label='Redução de Tempo', color='#e74c3c', alpha=0.8)
            
            ax.set_xlabel('Cenário', fontsize=12, fontweight='bold')
            ax.set_ylabel('Redução (%)', fontsize=12, fontweight='bold')
            ax.set_title(f'Ganho de Eficiência vs {base_scenario["Cenário"]}', 
                        fontsize=14, fontweight='bold', pad=20)
            ax.set_xticks(x)
            ax.set_xticklabels(eff_df['Cenário'], rotation=45)
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')
            
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    sign = '+' if height > 0 else ''
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{sign}{height:.1f}%', ha='center', va='bottom' if height > 0 else 'top',
                           fontsize=10, fontweight='bold')
            
            plt.tight_layout()
            plt.savefig(f"{out_prefix}_efficiency_gain.png", dpi=300, bbox_inches='tight')
            plt.show()
    
    # --- GRÁFICO 4: Resultados dos Jogos ---
    fig, ax = plt.subplots(figsize=(10, 6))
    
    result_stats = []
    for scenario in scenarios:
        scenario_data = df[df['scenario'] == scenario]
        if not scenario_data.empty:
            # Pegar resultado único por jogo
            game_results = scenario_data.groupby('game')['game_result'].first()
            
            # Contar resultados
            wins_x = (game_results == 'X').sum()
            wins_o = (game_results == 'O').sum()
            draws = (game_results == 'Draw').sum()
            total_games = len(game_results)
            
            result_stats.append({
                'Cenário': scenario,
                'Vitórias X (%)': wins_x / total_games * 100,
                'Vitórias O (%)': wins_o / total_games * 100,
                'Empates (%)': draws / total_games * 100,
                'Total Jogos': total_games
            })
    
    if result_stats:
        results_df = pd.DataFrame(result_stats)
        
        x = np.arange(len(results_df))
        width = 0.25
        
        bars1 = ax.bar(x - width, results_df['Vitórias X (%)'], width,
                      label='Vitórias X', color='#3498db', alpha=0.8)
        bars2 = ax.bar(x, results_df['Vitórias O (%)'], width,
                      label='Vitórias O', color='#e74c3c', alpha=0.8)
        bars3 = ax.bar(x + width, results_df['Empates (%)'], width,
                      label='Empates', color='#2ecc71', alpha=0.8)
        
        ax.set_xlabel('Cenário', fontsize=12, fontweight='bold')
        ax.set_ylabel('Percentual (%)', fontsize=12, fontweight='bold')
        ax.set_title('Distribuição de Resultados por Cenário', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(results_df['Cenário'], rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # Adicionar valores totais
        for i, row in results_df.iterrows():
            ax.text(i, 105, f"n={row['Total Jogos']}", 
                   ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f"{out_prefix}_game_results.png", dpi=300, bbox_inches='tight')
        plt.show()
    
    # --- IMPRIMIR RELATÓRIO DETALHADO ---
    print("\n" + "="*70)
    print("RELATÓRIO COMPARATIVO - TODOS OS CENÁRIOS")
    print("="*70)
    
    for scenario in scenarios:
        scenario_data = ia_moves[ia_moves['scenario'] == scenario]
        if not scenario_data.empty:
            print(f"\n{scenario}:")
            print("-" * 50)
            
            # Estatísticas de nós
            nodes = scenario_data['nodes'].dropna()
            print(f"Nós por jogada:")
            print(f"  Média: {nodes.mean():.0f}")
            print(f"  Mediana: {nodes.median():.0f}")
            print(f"  Mín: {nodes.min():.0f}")
            print(f"  Máx: {nodes.max():.0f}")
            
            # Estatísticas de tempo
            times = scenario_data['time'].dropna()
            print(f"\nTempo por jogada:")
            print(f"  Média: {times.mean():.4f}s")
            print(f"  Mediana: {times.median():.4f}s")
            
            # Resultados
            game_results = df[df['scenario'] == scenario].groupby('game')['game_result'].first()
            wins_x = (game_results == 'X').sum()
            wins_o = (game_results == 'O').sum()
            draws = (game_results == 'Draw').sum()
            total = len(game_results)
            
            print(f"\nResultados ({total} jogos):")
            print(f"  Vitórias X: {wins_x} ({wins_x/total*100:.1f}%)")
            print(f"  Vitórias O: {wins_o} ({wins_o/total*100:.1f}%)")
            print(f"  Empates: {draws} ({draws/total*100:.1f}%)")
    
    print("\n" + "="*70)
    print("ANÁLISE COMPARATIVA:")
    print("="*70)
    
    # Comparar algoritmos
    algorithms = ['minimax', 'alphabeta']
    for alg in algorithms:
        alg_data = ia_moves[ia_moves['algorithm'] == alg]
        if not alg_data.empty:
            print(f"\n{alg.upper()}:")
            print(f"  Média de nós/jogada: {alg_data['nodes'].mean():.0f}")
            print(f"  Média de tempo/jogada: {alg_data['time'].mean():.4f}s")
            print(f"  Total de jogadas analisadas: {len(alg_data)}")

# ---------------------
# Função principal
# ---------------------

def main():
    print("=== ANÁLISE COMPLETA - JOGO DA VELHA ===")
    print("Testando TODOS os cenários de combinação:")
    print("1. Minimax vs Minimax")
    print("2. Minimax vs Poda Alfa-Beta")
    print("3. Poda Alfa-Beta vs Minimax")
    print("4. Poda Alfa-Beta vs Poda Alfa-Beta")
    
    print("\nEscolha o modo de análise:")
    print("1 - Batch completo (todos cenários)")
    print("2 - Humano vs Computador (interativo)")
    
    choice = input("\nEscolha (1/2): ").strip()
    
    if choice == "1":
        try:
            n = int(input("Número de jogos por cenário (ex: 50): ").strip())
        except:
            n = 50
        
        print(f"\nExecutando {n} jogos para cada um dos 4 cenários...")
        print("Isso pode levar alguns minutos...")
        
        df = test_all_scenarios(num_games_per_scenario=n, seed=42)
        analyze_all_scenarios(df, out_prefix="analysis_complete")
        
        print("\n" + "="*70)
        print("ANÁLISE CONCLUÍDA!")
        print("="*70)
        print("\nGrÁficos gerados:")
        print("1. analysis_complete_nodes_by_scenario.png")
        print("2. analysis_complete_performance_comparison.png")
        print("3. analysis_complete_efficiency_gain.png")
        print("4. analysis_complete_game_results.png")
        
        # Salvar dados para referência futura
        df.to_csv("dados_completos_analise.csv", index=False)
        print("\nDados completos salvos em: dados_completos_analise.csv")
    
    elif choice == "2":
        print("\nModo interativo - Humano vs Computador")
        print("Escolha o algoritmo da IA:")
        print("1 - Minimax")
        print("2 - Poda Alfa-Beta")
        
        alg_choice = input("Algoritmo (1/2): ").strip()
        algorithm = "minimax" if alg_choice == "1" else "alphabeta"
        
        print("\nVocê deseja ser X (começa) ou O (segundo)?")
        human_player = input("Escolha (X/O): ").strip().upper()
        if human_player not in ("X", "O"):
            human_player = "X"
        
        ai_player = "O" if human_player == "X" else "X"
        
        # Executar jogo interativo
        board = new_board()
        current = "X"
        
        print(f"\nVocê está jogando como {human_player}")
        print("Digite posições de 1 a 9")
        
        while True:
            display(board)
            result = game_result(board)
            if result is not None:
                print(f"\nResultado: {result}")
                break
            
            if current == ai_player:
                print(f"\nIA ({ai_player}) pensando...")
                move, counters, elapsed = get_move_for_player(
                    board, ai_player, algorithm, {"nodes": 0}
                )
                
                if move is not None:
                    make_move(board, move, ai_player)
                    print(f"IA jogou na posição {move + 1}")
                    print(f"Nós expandidos: {counters['nodes']}")
                    print(f"Tempo: {elapsed:.4f}s")
            else:
                moves = available_moves(board)
                if not moves:
                    break
                
                print(f"\nSua vez ({human_player})")
                s = input("Posição (1-9) ou 'q' para sair: ").strip()
                
                if s.lower() == 'q':
                    print("Jogo encerrado.")
                    break
                
                try:
                    pos = int(s)
                    idx = pos - 1
                    if idx not in moves:
                        print("Posição inválida!")
                        continue
                    
                    make_move(board, idx, current)
                except ValueError:
                    print("Entrada inválida!")
                    continue
            
            current = "O" if current == "X" else "X"
    
    else:
        print("Opção inválida!")

if __name__ == "__main__":
    main()