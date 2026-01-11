"""
Script de análise para o projeto "Jogo da Velha".
Testa TODOS os cenários de combinação de algoritmos.
"""

from typing import List, Optional, Dict, Any, Tuple
import time
import random
import statistics
from collections import defaultdict
import numpy as np
import os
import json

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
# Variáveis globais para armazenar dados das partidas
# ---------------------
game_history = {
    "minimax": [],
    "alphabeta": []
}

current_game_data = {
    "algorithm": "",
    "moves": [],
    "start_time": None,
    "ai_player": "",
    "human_player": "",
    "result": "",
    "mode": ""  # Novo campo para identificar o modo
}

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
# Funções para gerenciar histórico de jogos
# ---------------------

def save_game_data():
    """Salva os dados da partida atual no histórico."""
    global current_game_data, game_history
    
    if current_game_data["algorithm"] and current_game_data["moves"]:
        game_data = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "algorithm": current_game_data["algorithm"],
            "ai_player": current_game_data["ai_player"],
            "human_player": current_game_data["human_player"],
            "result": current_game_data["result"],
            "mode": current_game_data["mode"],
            "moves": current_game_data["moves"],
            "total_moves": len(current_game_data["moves"]),
            "ai_moves": [m for m in current_game_data["moves"] if m["player"] == current_game_data["ai_player"]],
            "ai_nodes": sum(m["nodes"] for m in current_game_data["moves"] if m["player"] == current_game_data["ai_player"]),
            "ai_time": sum(m["time"] for m in current_game_data["moves"] if m["player"] == current_game_data["ai_player"])
        }
        
        game_history[current_game_data["algorithm"]].append(game_data)
        
        # Resetar dados da partida atual
        current_game_data = {
            "algorithm": "",
            "moves": [],
            "start_time": None,
            "ai_player": "",
            "human_player": "",
            "result": "",
            "mode": ""
        }

def start_new_game(algorithm: str, ai_player: str, human_player: str, mode: str = "humano_vs_ia"):
    """Inicia uma nova partida no histórico."""
    global current_game_data
    current_game_data = {
        "algorithm": algorithm,
        "moves": [],
        "start_time": time.time(),
        "ai_player": ai_player,
        "human_player": human_player,
        "result": "",
        "mode": mode
    }

def add_move_to_game(player: str, move: int, nodes: int = 0, move_time: float = 0.0):
    """Adiciona uma jogada ao registro da partida atual."""
    global current_game_data
    current_game_data["moves"].append({
        "player": player,
        "move": move,
        "nodes": nodes,
        "time": move_time,
        "timestamp": time.time() - current_game_data["start_time"]
    })

def set_game_result(result: str):
    """Define o resultado da partida atual."""
    global current_game_data
    current_game_data["result"] = result

# ---------------------
# Função para jogar uma partida interativa (Humano vs IA)
# ---------------------

def play_interactive_game() -> bool:
    """Joga uma partida interativa Humano vs Computador."""
    print("\n" + "="*50)
    print("NOVA PARTIDA - HUMANO vs IA")
    print("="*50)
    
    # Escolher algoritmo
    print("\nEscolha o algoritmo da IA:")
    print("1 - Minimax")
    print("2 - Poda Alfa-Beta")
    
    alg_choice = input("Algoritmo (1/2): ").strip()
    if alg_choice not in ["1", "2"]:
        print("Escolha inválida!")
        return False
    
    algorithm = "minimax" if alg_choice == "1" else "alphabeta"
    algorithm_name = "Minimax" if algorithm == "minimax" else "Poda Alfa-Beta"
    
    # Escolher quem começa
    print("\nVocê deseja começar?")
    print("1 - Sim (eu começo como X)")
    print("2 - Não (IA começa como X)")
    
    start_choice = input("Escolha (1/2): ").strip()
    if start_choice == "1":
        human_player = "X"
        ai_player = "O"
        human_starts = True
    else:
        human_player = "O"
        ai_player = "X"
        human_starts = False
    
    # Iniciar nova partida no histórico
    start_new_game(algorithm, ai_player, human_player, "humano_vs_ia")
    
    print(f"\nConfiguração da partida:")
    print(f"  Algoritmo da IA: {algorithm_name}")
    print(f"  Você: {human_player}")
    print(f"  IA: {ai_player}")
    print(f"  Quem começa: {'Você' if human_starts else 'IA'}")
    print("\n" + "-"*50)
    
    # Iniciar jogo
    board = new_board()
    current_player = "X"
    
    print("\nTabuleiro inicial:")
    display(board)
    
    while True:
        result = game_result(board)
        if result is not None:
            print(f"\n{'='*50}")
            print(f"FIM DO JOGO!")
            if result == "Draw":
                print("EMPATE!")
                game_result_text = "Empate"
            else:
                winner = "VOCÊ" if result == human_player else "IA"
                print(f"{winner} VENCEU!")
                game_result_text = f"Vitória da {'IA' if result == ai_player else 'Humano'}"
            
            print("="*50)
            set_game_result(game_result_text)
            break
        
        if current_player == ai_player:
            # Vez da IA
            print(f"\nIA ({ai_player}) está pensando...")
            move, counters, elapsed = get_move_for_player(
                board, ai_player, algorithm, {"nodes": 0}
            )
            
            if move is None:
                print("Sem movimentos disponíveis!")
                break
            
            make_move(board, move, ai_player)
            
            # Registrar jogada da IA
            add_move_to_game(ai_player, move + 1, counters["nodes"], elapsed)
            
            print(f"IA jogou na posição {move + 1}")
            print(f"  Nós expandidos: {counters['nodes']:,}")
            print(f"  Tempo de cálculo: {elapsed:.4f} segundos")
            
        else:
            # Vez do humano
            moves = available_moves(board)
            if not moves:
                print("Sem movimentos disponíveis!")
                break
            
            print(f"\nSua vez ({human_player})")
            print("Posições disponíveis:", [m + 1 for m in moves])
            
            while True:
                s = input("Digite a posição (1-9) ou 'q' para desistir: ").strip()
                
                if s.lower() == 'q':
                    print("Você desistiu!")
                    set_game_result("Desistência do Humano")
                    return True
                
                try:
                    pos = int(s)
                    idx = pos - 1
                    if idx in moves:
                        make_move(board, idx, human_player)
                        # Registrar jogada do humano
                        add_move_to_game(human_player, pos, 0, 0.0)
                        break
                    else:
                        print("Posição inválida ou ocupada!")
                except ValueError:
                    print("Entrada inválida! Digite um número de 1 a 9.")
        
        # Mostrar tabuleiro atualizado
        print(f"\nTabuleiro após jogada do {current_player}:")
        display(board)
        
        # Alternar jogador
        current_player = "O" if current_player == "X" else "X"
    
    # Salvar dados da partida
    save_game_data()
    
    # Mostrar resumo da partida
    print("\n" + "="*50)
    print("RESUMO DA PARTIDA")
    print("="*50)
    
    game_data = game_history[algorithm][-1]  # Última partida
    
    ai_moves = [m for m in game_data["moves"] if m["player"] == ai_player]
    
    print(f"Algoritmo: {algorithm_name}")
    print(f"Resultado: {game_data['result']}")
    print(f"Total de jogadas: {game_data['total_moves']}")
    print(f"Jogadas da IA: {len(ai_moves)}")
    
    if ai_moves:
        total_nodes = sum(m["nodes"] for m in ai_moves)
        total_time = sum(m["time"] for m in ai_moves)
        avg_nodes = total_nodes / len(ai_moves)
        avg_time = total_time / len(ai_moves)
        
        print(f"Nós expandidos pela IA:")
        print(f"  Total: {total_nodes:,}")
        print(f"  Média por jogada: {avg_nodes:,.0f}")
        print(f"Tempo de processamento da IA:")
        print(f"  Total: {total_time:.4f} segundos")
        print(f"  Média por jogada: {avg_time:.4f} segundos")
    
    print("="*50)
    
    return True

# ---------------------
# NOVA FUNÇÃO: Modo Computador vs Computador
# ---------------------

def play_computer_vs_computer() -> bool:
    """Joga uma partida Computador vs Computador."""
    print("\n" + "="*50)
    print("NOVA PARTIDA - COMPUTADOR vs COMPUTADOR")
    print("="*50)
    
    # Escolher algoritmos para ambos os jogadores
    print("\nEscolha o algoritmo para o Jogador X:")
    print("1 - Minimax")
    print("2 - Poda Alfa-Beta")
    
    x_choice = input("Algoritmo para X (1/2): ").strip()
    if x_choice not in ["1", "2"]:
        print("Escolha inválida!")
        return False
    
    x_algorithm = "minimax" if x_choice == "1" else "alphabeta"
    x_name = "Minimax" if x_algorithm == "minimax" else "Poda Alfa-Beta"
    
    print("\nEscolha o algoritmo para o Jogador O:")
    print("1 - Minimax")
    print("2 - Poda Alfa-Beta")
    
    o_choice = input("Algoritmo para O (1/2): ").strip()
    if o_choice not in ["1", "2"]:
        print("Escolha inválida!")
        return False
    
    o_algorithm = "minimax" if o_choice == "1" else "alphabeta"
    o_name = "Minimax" if o_algorithm == "minimax" else "Poda Alfa-Beta"
    
    # Configurar velocidade (opcional)
    print("\nEscolha a velocidade do jogo:")
    print("1 - Rápido (sem pausa entre jogadas)")
    print("2 - Normal (1 segundo entre jogadas)")
    print("3 - Lento (2 segundos entre jogadas)")
    
    speed_choice = input("Velocidade (1/2/3): ").strip()
    if speed_choice == "1":
        delay = 0.0
    elif speed_choice == "2":
        delay = 1.0
    elif speed_choice == "3":
        delay = 2.0
    else:
        delay = 1.0  # Padrão
    
    print(f"\nConfiguração da partida:")
    print(f"  Jogador X: {x_name}")
    print(f"  Jogador O: {o_name}")
    print(f"  Velocidade: {'Rápido' if delay == 0 else 'Normal' if delay == 1 else 'Lento'}")
    print("\n" + "-"*50)
    
    # Iniciar jogo
    board = new_board()
    current_player = "X"
    
    print("\nTabuleiro inicial:")
    display(board)
    
    # Coletar estatísticas
    x_stats = {"nodes": 0, "time": 0.0, "moves": 0}
    o_stats = {"nodes": 0, "time": 0.0, "moves": 0}
    all_moves = []
    
    while True:
        result = game_result(board)
        if result is not None:
            print(f"\n{'='*50}")
            print(f"FIM DO JOGO!")
            if result == "Draw":
                print("EMPATE!")
                game_result_text = "Empate"
            else:
                winner = "X" if result == "X" else "O"
                print(f"JOGADOR {winner} VENCEU!")
                game_result_text = f"Vitória do {winner}"
            
            print("="*50)
            break
        
        # Determinar algoritmo atual
        if current_player == "X":
            algorithm = x_algorithm
            stats = x_stats
            player_name = f"X ({x_name})"
        else:
            algorithm = o_algorithm
            stats = o_stats
            player_name = f"O ({o_name})"
        
        # Vez do computador
        print(f"\n{player_name} está pensando...")
        move, counters, elapsed = get_move_for_player(
            board, current_player, algorithm, {"nodes": 0}
        )
        
        if move is None:
            print("Sem movimentos disponíveis!")
            break
        
        make_move(board, move, current_player)
        
        # Atualizar estatísticas
        stats["nodes"] += counters["nodes"]
        stats["time"] += elapsed
        stats["moves"] += 1
        
        # Registrar jogada
        all_moves.append({
            "player": current_player,
            "algorithm": algorithm,
            "move": move + 1,
            "nodes": counters["nodes"],
            "time": elapsed
        })
        
        print(f"{player_name} jogou na posição {move + 1}")
        print(f"  Nós expandidos: {counters['nodes']:,}")
        print(f"  Tempo de cálculo: {elapsed:.4f} segundos")
        
        # Mostrar tabuleiro atualizado
        print(f"\nTabuleiro após jogada do {current_player}:")
        display(board)
        
        # Pausa entre jogadas (se configurado)
        if delay > 0:
            time.sleep(delay)
        
        # Alternar jogador
        current_player = "O" if current_player == "X" else "X"
    
    # Salvar dados da partida no histórico do algoritmo vencedor (ou ambos em caso de empate)
    if result == "X":
        save_computer_game_data(x_algorithm, "X", "O", game_result_text, all_moves, "computador_vs_computador")
    elif result == "O":
        save_computer_game_data(o_algorithm, "O", "X", game_result_text, all_moves, "computador_vs_computador")
    else:
        # Empate - salvar em ambos
        save_computer_game_data(x_algorithm, "X", "O", game_result_text, all_moves, "computador_vs_computador")
        save_computer_game_data(o_algorithm, "O", "X", game_result_text, all_moves, "computador_vs_computador")
    
    # Mostrar resumo da partida
    print("\n" + "="*50)
    print("RESUMO DA PARTIDA (Computador vs Computador)")
    print("="*50)
    
    print(f"Resultado: {game_result_text}")
    print(f"Total de jogadas: {len(all_moves)}")
    print(f"Jogadas de X: {x_stats['moves']}")
    print(f"Jogadas de O: {o_stats['moves']}")
    
    print("\nESTATÍSTICAS DO JOGADOR X:")
    print(f"  Nós expandidos total: {x_stats['nodes']:,}")
    print(f"  Tempo total: {x_stats['time']:.4f} segundos")
    if x_stats['moves'] > 0:
        print(f"  Média nós/jogada: {x_stats['nodes'] / x_stats['moves']:,.0f}")
        print(f"  Média tempo/jogada: {x_stats['time'] / x_stats['moves']:.4f} segundos")
    
    print("\nESTATÍSTICAS DO JOGADOR O:")
    print(f"  Nós expandidos total: {o_stats['nodes']:,}")
    print(f"  Tempo total: {o_stats['time']:.4f} segundos")
    if o_stats['moves'] > 0:
        print(f"  Média nós/jogada: {o_stats['nodes'] / o_stats['moves']:,.0f}")
        print(f"  Média tempo/jogada: {o_stats['time'] / o_stats['moves']:.4f} segundos")
    
    print("\nCOMPARAÇÃO:")
    if x_stats['moves'] > 0 and o_stats['moves'] > 0:
        x_avg_nodes = x_stats['nodes'] / x_stats['moves']
        o_avg_nodes = o_stats['nodes'] / o_stats['moves']
        x_avg_time = x_stats['time'] / x_stats['moves']
        o_avg_time = o_stats['time'] / o_stats['moves']
        
        print(f"  Diferença nós/jogada: {abs(x_avg_nodes - o_avg_nodes):,.0f} nós")
        print(f"  Diferença tempo/jogada: {abs(x_avg_time - o_avg_time):.4f} segundos")
        
        if x_avg_nodes < o_avg_nodes:
            print(f"  Mais eficiente em nós: X ({x_avg_nodes:,.0f} vs {o_avg_nodes:,.0f})")
        else:
            print(f"  Mais eficiente em nós: O ({o_avg_nodes:,.0f} vs {x_avg_nodes:,.0f})")
        
        if x_avg_time < o_avg_time:
            print(f"  Mais rápido: X ({x_avg_time:.4f}s vs {o_avg_time:.4f}s)")
        else:
            print(f"  Mais rápido: O ({o_avg_time:.4f}s vs {x_avg_time:.4f}s)")
    
    print("="*50)
    
    return True

def save_computer_game_data(algorithm: str, ai_player: str, opponent: str, 
                           result: str, moves: List[Dict], mode: str):
    """Salva dados de uma partida computador vs computador no histórico."""
    global game_history
    
    # Filtrar jogadas do algoritmo específico
    ai_moves = [m for m in moves if m["player"] == ai_player]
    
    if ai_moves:
        game_data = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "algorithm": algorithm,
            "ai_player": ai_player,
            "human_player": opponent,
            "result": result,
            "mode": mode,
            "moves": moves,  # Todas as jogadas
            "total_moves": len(moves),
            "ai_moves": ai_moves,
            "ai_nodes": sum(m["nodes"] for m in ai_moves),
            "ai_time": sum(m["time"] for m in ai_moves)
        }
        
        game_history[algorithm].append(game_data)

# ---------------------
# Funções para gerar relatório após partidas
# ---------------------

def generate_single_game_report(algorithm: str):
    """Gera relatório para uma única partida."""
    if not game_history[algorithm]:
        print("Nenhuma partida registrada para este algoritmo!")
        return
    
    game_data = game_history[algorithm][-1]  # Última partida
    algorithm_name = "Minimax" if algorithm == "minimax" else "Poda Alfa-Beta"
    mode_name = "Humano vs IA" if game_data["mode"] == "humano_vs_ia" else "Computador vs Computador"
    
    print("\n" + "="*70)
    print(f"RELATÓRIO DA PARTIDA - {algorithm_name}")
    print(f"Modo: {mode_name}")
    print("="*70)
    
    # Dados da IA
    ai_moves = [m for m in game_data["moves"] if m["player"] == game_data["ai_player"]]
    
    if not ai_moves:
        print("Nenhuma jogada da IA registrada!")
        return
    
    # Criar DataFrame para análise
    df = pd.DataFrame(ai_moves)
    
    # --- GRÁFICO 1: Nós por jogada ---
    plt.figure(figsize=(10, 6))
    plt.bar(range(1, len(df) + 1), df['nodes'], color='skyblue', edgecolor='black')
    plt.xlabel('Número da Jogada da IA', fontsize=12, fontweight='bold')
    plt.ylabel('Nós Expandidos', fontsize=12, fontweight='bold')
    plt.title(f'Nós Expandidos por Jogada - {algorithm_name}\n{game_data["result"]} ({mode_name})', 
              fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Adicionar valores nas barras
    for i, (idx, row) in enumerate(df.iterrows()):
        plt.text(i + 1, row['nodes'], f'{row["nodes"]:,}', 
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"relatorio_partida_{algorithm}_nodes.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # --- GRÁFICO 2: Tempo por jogada ---
    plt.figure(figsize=(10, 6))
    plt.bar(range(1, len(df) + 1), df['time'], color='lightcoral', edgecolor='black')
    plt.xlabel('Número da Jogada da IA', fontsize=12, fontweight='bold')
    plt.ylabel('Tempo (segundos)', fontsize=12, fontweight='bold')
    plt.title(f'Tempo de Processamento por Jogada - {algorithm_name}\n{game_data["result"]} ({mode_name})', 
              fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Adicionar valores nas barras
    for i, (idx, row) in enumerate(df.iterrows()):
        plt.text(i + 1, row['time'], f'{row["time"]:.4f}s', 
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"relatorio_partida_{algorithm}_time.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # --- GRÁFICO 3: Evolução durante o jogo ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Nós acumulados
    nodes_cumulative = df['nodes'].cumsum()
    ax1.plot(range(1, len(nodes_cumulative) + 1), nodes_cumulative, 
            'o-', linewidth=2, markersize=8, color='blue')
    ax1.set_xlabel('Número da Jogada da IA', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Nós Acumulados', fontsize=11, fontweight='bold')
    ax1.set_title('Nós Expandidos (Acumulado)', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.fill_between(range(1, len(nodes_cumulative) + 1), 0, nodes_cumulative, alpha=0.3)
    
    # Tempo acumulado
    time_cumulative = df['time'].cumsum()
    ax2.plot(range(1, len(time_cumulative) + 1), time_cumulative, 
            's-', linewidth=2, markersize=8, color='red')
    ax2.set_xlabel('Número da Jogada da IA', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Tempo Acumulado (s)', fontsize=11, fontweight='bold')
    ax2.set_title('Tempo de Processamento (Acumulado)', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.fill_between(range(1, len(time_cumulative) + 1), 0, time_cumulative, alpha=0.3)
    
    plt.suptitle(f'Evolução do Desempenho - {algorithm_name}\n{game_data["result"]} ({mode_name})', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"relatorio_partida_{algorithm}_evolution.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # --- GRÁFICO 4: Resumo estatístico ---
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metrics = ['nodes', 'time']
    colors = ['skyblue', 'lightcoral']
    positions = np.arange(len(metrics))
    
    means = [df['nodes'].mean(), df['time'].mean()]
    stds = [df['nodes'].std(), df['time'].std()]
    
    bars = ax.bar(positions, means, yerr=stds, 
                 color=colors, edgecolor='black', 
                 capsize=10, alpha=0.8)
    
    ax.set_xlabel('Métrica', fontsize=12, fontweight='bold')
    ax.set_ylabel('Valor', fontsize=12, fontweight='bold')
    ax.set_title(f'Estatísticas da Partida - {algorithm_name}\n{game_data["result"]} ({mode_name})', 
                fontsize=14, fontweight='bold')
    ax.set_xticks(positions)
    ax.set_xticklabels(['Nós por Jogada', 'Tempo por Jogada (s)'])
    ax.grid(True, alpha=0.3, axis='y')
    
    # Adicionar valores nas barras
    for bar, mean in zip(bars, means):
        height = bar.get_height()
        if bar.get_x() == 0:  # Nós
            ax.text(bar.get_x() + bar.get_width()/2., height, 
                   f'{mean:,.0f}', ha='center', va='bottom', fontweight='bold')
        else:  # Tempo
            ax.text(bar.get_x() + bar.get_width()/2., height, 
                   f'{mean:.4f}s', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"relatorio_partida_{algorithm}_stats.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # Imprimir relatório detalhado
    print(f"\nALGORITMO: {algorithm_name}")
    print(f"MODO: {mode_name}")
    print(f"RESULTADO: {game_data['result']}")
    print(f"DATA/HORA: {game_data['timestamp']}")
    print(f"TOTAL DE JOGADAS: {game_data['total_moves']}")
    print(f"JOGADAS DA IA: {len(ai_moves)}")
    print(f"JOGADAS DO OPONENTE: {game_data['total_moves'] - len(ai_moves)}")
    
    print("\n" + "-"*70)
    print("DESEMPENHO DA IA:")
    print("-"*70)
    
    total_nodes = df['nodes'].sum()
    total_time = df['time'].sum()
    
    print(f"Nós expandidos:")
    print(f"  Total: {total_nodes:,}")
    print(f"  Média por jogada: {df['nodes'].mean():,.0f}")
    print(f"  Mediana: {df['nodes'].median():,.0f}")
    print(f"  Mínimo: {df['nodes'].min():,}")
    print(f"  Máximo: {df['nodes'].max():,}")
    
    print(f"\nTempo de processamento:")
    print(f"  Total: {total_time:.4f} segundos")
    print(f"  Média por jogada: {df['time'].mean():.4f} segundos")
    print(f"  Mediana: {df['time'].median():.4f} segundos")
    print(f"  Mínimo: {df['time'].min():.4f} segundos")
    print(f"  Máximo: {df['time'].max():.4f} segundos")
    
    print("\n" + "-"*70)
    print("DETALHES POR JOGADA:")
    print("-"*70)
    
    for i, (idx, row) in enumerate(df.iterrows()):
        print(f"Jogada {i+1}:")
        print(f"  Posição: {row['move']}")
        print(f"  Nós expandidos: {row['nodes']:,}")
        print(f"  Tempo: {row['time']:.4f}s")
    
    print("\n" + "="*70)
    print(f"GrÁficos gerados:")
    print(f"1. relatorio_partida_{algorithm}_nodes.png")
    print(f"2. relatorio_partida_{algorithm}_time.png")
    print(f"3. relatorio_partida_{algorithm}_evolution.png")
    print(f"4. relatorio_partida_{algorithm}_stats.png")
    print("="*70)

def generate_comparative_report():
    """Gera relatório comparativo entre Minimax e Poda Alfa-Beta."""
    if not game_history["minimax"] and not game_history["alphabeta"]:
        print("Nenhuma partida registrada!")
        return
    
    print("\n" + "="*70)
    print("RELATÓRIO COMPARATIVO - MINIMAX vs PODA ALFA-BETA")
    print("="*70)
    
    # Preparar dados para comparação
    comparison_data = []
    
    for algorithm in ["minimax", "alphabeta"]:
        if game_history[algorithm]:
            for game in game_history[algorithm]:
                ai_moves = [m for m in game["moves"] if m["player"] == game["ai_player"]]
                if ai_moves:
                    df = pd.DataFrame(ai_moves)
                    comparison_data.append({
                        "algorithm": algorithm,
                        "algorithm_name": "Minimax" if algorithm == "minimax" else "Poda Alfa-Beta",
                        "mode": game["mode"],
                        "result": game["result"],
                        "total_nodes": df['nodes'].sum(),
                        "total_time": df['time'].sum(),
                        "avg_nodes": df['nodes'].mean(),
                        "avg_time": df['time'].mean(),
                        "num_moves": len(ai_moves)
                    })
    
    if not comparison_data:
        print("Nenhum dado válido para comparação!")
        return
    
    df_comparison = pd.DataFrame(comparison_data)
    
    # --- GRÁFICO 1: Comparação de nós expandidos ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Boxplot de nós por algoritmo
    nodes_data = []
    time_data = []
    labels = []
    
    for algorithm in ["minimax", "alphabeta"]:
        alg_data = df_comparison[df_comparison['algorithm'] == algorithm]
        if len(alg_data) > 0:
            nodes_data.append(alg_data['avg_nodes'].values)
            time_data.append(alg_data['avg_time'].values)
            labels.append("Minimax" if algorithm == "minimax" else "Poda Alfa-Beta")
    
    if nodes_data:
        # Nós por jogada
        bp1 = ax1.boxplot(nodes_data, labels=labels, patch_artist=True)
        colors = ['#3498db', '#e74c3c']
        for patch, color in zip(bp1['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax1.set_ylabel('Nós por Jogada (Média)', fontsize=12, fontweight='bold')
        ax1.set_title('Comparação: Nós Expandidos', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Tempo por jogada
        bp2 = ax2.boxplot(time_data, labels=labels, patch_artist=True)
        for patch, color in zip(bp2['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax2.set_ylabel('Tempo por Jogada (s) - Média', fontsize=12, fontweight='bold')
        ax2.set_title('Comparação: Tempo de Processamento', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Comparação: Minimax vs Poda Alfa-Beta', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig("relatorio_comparativo_performance.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # --- GRÁFICO 2: Ganho de eficiência ---
    if "minimax" in df_comparison['algorithm'].values and "alphabeta" in df_comparison['algorithm'].values:
        minimax_avg = df_comparison[df_comparison['algorithm'] == 'minimax']['avg_nodes'].mean()
        alphabeta_avg = df_comparison[df_comparison['algorithm'] == 'alphabeta']['avg_nodes'].mean()
        
        minimax_time = df_comparison[df_comparison['algorithm'] == 'minimax']['avg_time'].mean()
        alphabeta_time = df_comparison[df_comparison['algorithm'] == 'alphabeta']['avg_time'].mean()
        
        if minimax_avg > 0:
            nodes_reduction = ((minimax_avg - alphabeta_avg) / minimax_avg) * 100
            time_reduction = ((minimax_time - alphabeta_time) / minimax_time) * 100
            
            fig, ax = plt.subplots(figsize=(10, 6))
            
            metrics = ['Redução de Nós', 'Redução de Tempo']
            reductions = [nodes_reduction, time_reduction]
            colors = ['green' if r > 0 else 'red' for r in reductions]
            
            bars = ax.bar(metrics, reductions, color=colors, alpha=0.8, edgecolor='black')
            
            ax.set_ylabel('Redução (%)', fontsize=12, fontweight='bold')
            ax.set_title('Ganho de Eficiência: Poda Alfa-Beta vs Minimax\n(Positivo = Melhoria)', 
                        fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
            
            for bar, reduction in zip(bars, reductions):
                height = bar.get_height()
                sign = '+' if height > 0 else ''
                ax.text(bar.get_x() + bar.get_width()/2., height, 
                       f'{sign}{reduction:.1f}%', ha='center', 
                       va='bottom' if height > 0 else 'top', 
                       fontweight='bold', fontsize=12)
            
            plt.tight_layout()
            plt.savefig("relatorio_comparativo_efficiency.png", dpi=300, bbox_inches='tight')
            plt.show()
    
    # --- GRÁFICO 3: Resultados dos jogos ---
    fig, ax = plt.subplots(figsize=(10, 6))
    
    results_by_algorithm = {}
    for algorithm in ["minimax", "alphabeta"]:
        alg_data = df_comparison[df_comparison['algorithm'] == algorithm]
        if len(alg_data) > 0:
            results = alg_data['result'].value_counts()
            results_by_algorithm[algorithm] = results
    
    if results_by_algorithm:
        x = np.arange(len(["minimax", "alphabeta"]))
        width = 0.25
        
        # Determinar todos os resultados possíveis
        all_results = set()
        for results in results_by_algorithm.values():
            all_results.update(results.index)
        
        # Criar barras agrupadas
        for i, result_type in enumerate(sorted(all_results)):
            offset = (i - len(all_results)/2 + 0.5) * width
            values = []
            for algorithm in ["minimax", "alphabeta"]:
                if algorithm in results_by_algorithm and result_type in results_by_algorithm[algorithm]:
                    values.append(results_by_algorithm[algorithm][result_type])
                else:
                    values.append(0)
            
            bars = ax.bar(x + offset, values, width, label=result_type)
            
            # Adicionar valores nas barras
            for bar, value in zip(bars, values):
                if value > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                           f'{int(value)}', ha='center', va='bottom', fontsize=9)
        
        ax.set_xlabel('Algoritmo', fontsize=12, fontweight='bold')
        ax.set_ylabel('Número de Jogos', fontsize=12, fontweight='bold')
        ax.set_title('Resultados por Algoritmo', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(['Minimax', 'Poda Alfa-Beta'])
        ax.legend(title='Resultado')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig("relatorio_comparativo_results.png", dpi=300, bbox_inches='tight')
        plt.show()
    
    # Imprimir relatório comparativo
    print("\n" + "-"*70)
    print("ESTATÍSTICAS COMPARATIVAS:")
    print("-"*70)
    
    for algorithm in ["minimax", "alphabeta"]:
        alg_data = df_comparison[df_comparison['algorithm'] == algorithm]
        if len(alg_data) > 0:
            algorithm_name = "Minimax" if algorithm == "minimax" else "Poda Alfa-Beta"
            print(f"\n{algorithm_name}:")
            print(f"  Número de partidas: {len(alg_data)}")
            print(f"  Nós por jogada (média): {alg_data['avg_nodes'].mean():,.0f}")
            print(f"  Tempo por jogada (média): {alg_data['avg_time'].mean():.4f}s")
            print(f"  Resultados: {alg_data['result'].value_counts().to_dict()}")
    
    if "minimax" in df_comparison['algorithm'].values and "alphabeta" in df_comparison['algorithm'].values:
        print("\n" + "-"*70)
        print("ANÁLISE DE EFICIÊNCIA:")
        print("-"*70)
        
        minimax_nodes = df_comparison[df_comparison['algorithm'] == 'minimax']['avg_nodes'].mean()
        alphabeta_nodes = df_comparison[df_comparison['algorithm'] == 'alphabeta']['avg_nodes'].mean()
        
        minimax_time = df_comparison[df_comparison['algorithm'] == 'minimax']['avg_time'].mean()
        alphabeta_time = df_comparison[df_comparison['algorithm'] == 'alphabeta']['avg_time'].mean()
        
        if minimax_nodes > 0:
            nodes_improvement = ((minimax_nodes - alphabeta_nodes) / minimax_nodes) * 100
            time_improvement = ((minimax_time - alphabeta_time) / minimax_time) * 100
            
            print(f"Redução de nós: {nodes_improvement:.1f}%")
            print(f"Redução de tempo: {time_improvement:.1f}%")
            
            if nodes_improvement > 0 and time_improvement > 0:
                print("\nCONCLUSÃO: A poda alfa-beta é mais eficiente em ambos os aspectos!")
            elif nodes_improvement > 0:
                print("\nCONCLUSÃO: A poda alfa-beta expande menos nós, mas pode ser mais lenta.")
            elif time_improvement > 0:
                print("\nCONCLUSÃO: A poda alfa-beta é mais rápida, mas pode expandir mais nós.")
            else:
                print("\nCONCLUSÃO: O Minimax foi mais eficiente nesta análise.")
    
    print("\n" + "="*70)
    print("GrÁficos gerados:")
    print("1. relatorio_comparativo_performance.png")
    print("2. relatorio_comparativo_efficiency.png")
    print("3. relatorio_comparativo_results.png")
    print("="*70)

# ---------------------
# Função principal ATUALIZADA
# ---------------------

def main():
    print("="*70)
    print("JOGO DA VELHA - ANÁLISE DE ALGORITMOS")
    print("="*70)
    
    while True:
        print("\nMENU PRINCIPAL:")
        print("1. Jogar partida (Humano vs IA)")
        print("2. Jogar partida (Computador vs Computador)")  # NOVA OPÇÃO
        print("3. Ver relatório da última partida")
        print("4. Ver relatório comparativo (todas as partidas)")
        print("5. Sair")
        
        choice = input("\nEscolha uma opção (1-5): ").strip()
        
        if choice == "1":
            # Jogar uma partida Humano vs IA
            success = play_interactive_game()
            
            if success:
                # Perguntar se quer ver o relatório
                print("\nDeseja ver o relatório desta partida?")
                report_choice = input("(S/N): ").strip().upper()
                
                if report_choice == "S":
                    # Determinar qual algoritmo foi usado
                    if current_game_data.get("algorithm"):
                        algorithm = current_game_data["algorithm"]
                    else:
                        # Usar o último algoritmo com dados
                        if game_history["minimax"]:
                            algorithm = "minimax"
                        elif game_history["alphabeta"]:
                            algorithm = "alphabeta"
                        else:
                            print("Nenhum dado disponível!")
                            continue
                    
                    generate_single_game_report(algorithm)
            
            input("\nPressione Enter para continuar...")
        
        elif choice == "2":  # NOVA OPÇÃO
            # Jogar uma partida Computador vs Computador
            success = play_computer_vs_computer()
            
            if success:
                # Perguntar se quer ver o relatório
                print("\nDeseja ver o relatório desta partida?")
                report_choice = input("(S/N): ").strip().upper()
                
                if report_choice == "S":
                    print("\nPara qual algoritmo deseja ver o relatório?")
                    print("1. Algoritmo usado pelo Jogador X")
                    print("2. Algoritmo usado pelo Jogador O")
                    print("3. Ambos (comparativo)")
                    
                    report_alg = input("Escolha (1/2/3): ").strip()
                    
                    if report_alg == "1":
                        # Usar dados do último jogo para determinar algoritmo do X
                        last_game = None
                        if game_history["minimax"]:
                            last_game = game_history["minimax"][-1]
                        if game_history["alphabeta"]:
                            last_alphabeta = game_history["alphabeta"][-1]
                            if last_game is None or last_alphabeta["timestamp"] > last_game["timestamp"]:
                                last_game = last_alphabeta
                        
                        if last_game and last_game["mode"] == "computador_vs_computador":
                            algorithm = last_game["algorithm"]
                            generate_single_game_report(algorithm)
                        else:
                            print("Nenhuma partida Computador vs Computador encontrada!")
                    
                    elif report_alg == "2":
                        # Para ver o algoritmo do O, precisamos verificar ambos os históricos
                        print("Para ver o algoritmo do O, jogue primeiro uma partida Computador vs Computador.")
                    
                    elif report_alg == "3":
                        generate_comparative_report()
            
            input("\nPressione Enter para continuar...")
        
        elif choice == "3":
            # Ver relatório da última partida
            print("\nEscolha o algoritmo para ver o relatório:")
            print("1. Minimax")
            print("2. Poda Alfa-Beta")
            
            alg_choice = input("Opção (1-2): ").strip()
            
            if alg_choice == "1":
                algorithm = "minimax"
            elif alg_choice == "2":
                algorithm = "alphabeta"
            else:
                print("Opção inválida!")
                continue
            
            generate_single_game_report(algorithm)
            input("\nPressione Enter para continuar...")
        
        elif choice == "4":
            # Ver relatório comparativo
            generate_comparative_report()
            input("\nPressione Enter para continuar...")
        
        elif choice == "5":
            # Sair
            print("\nObrigado por jogar!")
            print("="*70)
            break
        
        else:
            print("Opção inválida! Tente novamente.")

if __name__ == "__main__":
    main()