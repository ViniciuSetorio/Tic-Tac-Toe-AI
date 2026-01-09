"""
Script de análise para o projeto "Jogo da Velha".
Gera gráficos comparando Minimax (força bruta) e Minimax com poda Alfa-Beta.

Objetivos exigidos pelo relatório:
1) Análise da execução de cada algoritmo considerando a quantidade de passos (nós expandidos) e o tempo necessário para encontrar a solução (gráficos).
2) Análise comparativa entre o custo da solução encontrada por cada algoritmo (custo = total de nós expandidos por jogo e comprimento da solução em número de jogadas).

Ao executar você poderá escolher entre dois modos:
- (1) Batch (simulado): roda várias partidas com o "humano" jogando aleatoriamente — útil para comparar estatísticas em massa.
- (2) Interativo (Humano x Computador): você joga manualmente no terminal contra a IA; o script mede e registra os tempos e nós expandidos pela IA durante cada partida e, após encerrar as partidas, gera os gráficos.

"""

from typing import List, Optional, Dict, Any
import time
import random
import statistics
from collections import defaultdict

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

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
# Versões instrumentadas do Minimax e Alfa-Beta
# para contar nós (expansões) e medir latência.
# ---------------------


def evaluate_local(board: Board, ai_player: str) -> int:
    winner = check_winner(board)
    if winner == ai_player:
        return 1
    elif winner is not None:
        return -1
    return 0


def minimax_count(
    board: Board,
    current_player: str,
    ai_player: str,
    counters: Dict[str, int],
    depth: int = 0,
) -> int:
    # incrementa contador de nós
    counters["nodes"] += 1

    winner = check_winner(board)
    if winner is not None:
        return evaluate_local(board, ai_player) * (10 - depth)

    if is_full(board):
        return 0

    opponent = "O" if current_player == "X" else "X"

    if current_player == ai_player:
        best = -float("inf")
        for m in available_moves(board):
            make_move(board, m, current_player)
            score = minimax_count(board, opponent, ai_player, counters, depth + 1)
            undo_move(board, m)
            if score > best:
                best = score
        return best
    else:
        best = float("inf")
        for m in available_moves(board):
            make_move(board, m, current_player)
            score = minimax_count(board, opponent, ai_player, counters, depth + 1)
            undo_move(board, m)
            if score < best:
                best = score
        return best


def best_move_minimax_count(
    board: Board, ai_player: str
) -> (Optional[int], Dict[str, int], float):
    counters = {"nodes": 0}
    moves = available_moves(board)
    if not moves:
        return None, counters, 0.0

    best_score = -float("inf")
    best_move: Optional[int] = None

    start = time.perf_counter()
    opponent = "O" if ai_player == "X" else "X"

    for m in moves:
        make_move(board, m, ai_player)
        score = minimax_count(board, opponent, ai_player, counters, depth=0)
        undo_move(board, m)
        if score > best_score:
            best_score = score
            best_move = m

    elapsed = time.perf_counter() - start
    return best_move, counters, elapsed


# Alfa-beta com contagem


def minimax_ab_count(
    board: Board,
    current_player: str,
    ai_player: str,
    alpha: float,
    beta: float,
    counters: Dict[str, int],
    depth: int = 0,
) -> int:
    counters["nodes"] += 1

    winner = check_winner(board)
    if winner is not None:
        return evaluate_local(board, ai_player) * (10 - depth)

    if is_full(board):
        return 0

    opponent = "O" if current_player == "X" else "X"

    if current_player == ai_player:
        value = -float("inf")
        for m in available_moves(board):
            make_move(board, m, current_player)
            value = max(
                value,
                minimax_ab_count(
                    board, opponent, ai_player, alpha, beta, counters, depth + 1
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
                    board, opponent, ai_player, alpha, beta, counters, depth + 1
                ),
            )
            undo_move(board, m)
            beta = min(beta, value)
            if beta <= alpha:
                break
        return value


def best_move_alphabeta_count(
    board: Board, ai_player: str
) -> (Optional[int], Dict[str, int], float):
    counters = {"nodes": 0}
    moves = available_moves(board)
    if not moves:
        return None, counters, 0.0

    best_score = -float("inf")
    best_move: Optional[int] = None
    alpha = -float("inf")
    beta = float("inf")

    start = time.perf_counter()
    opponent = "O" if ai_player == "X" else "X"

    for m in moves:
        make_move(board, m, ai_player)
        score = minimax_ab_count(
            board, opponent, ai_player, alpha, beta, counters, depth=0
        )
        undo_move(board, m)
        if score > best_score:
            best_score = score
            best_move = m
        alpha = max(alpha, best_score)

    elapsed = time.perf_counter() - start
    return best_move, counters, elapsed


# ---------------------
# Simulação Humano x Computador (2 modos)
# - batch: humano simulado aleatório (estatísticas em grande número)
# - interativo: humano real joga via terminal; o script mede IA em cada jogada
# ---------------------


def random_human_move(board: Board) -> Optional[int]:
    moves = available_moves(board)
    if not moves:
        return None
    return random.choice(moves)


def simulate_one_game(
    ai_algorithm: str, ai_player: str, seed: Optional[int] = None
) -> Dict[str, Any]:
    """Simula um jogo onde o humano joga aleatoriamente e a IA usa o algoritmo escolhido.

    Retorna um dicionário com dados por jogada e resultados agregados.
    """
    if seed is not None:
        random.seed(seed)

    board = new_board()
    current = "X"

    per_move_records = []
    total_nodes = 0
    total_time = 0.0

    while True:
        result = game_result(board)
        if result is not None:
            break

        if current == ai_player:
            # IA decide
            if ai_algorithm == "minimax":
                move, counters, elapsed = best_move_minimax_count(board, ai_player)
            else:
                move, counters, elapsed = best_move_alphabeta_count(board, ai_player)

            if move is None:
                # sem movimentos
                break

            make_move(board, move, ai_player)

            per_move_records.append(
                {
                    "player": ai_player,
                    "move": move,
                    "nodes": counters["nodes"],
                    "time": elapsed,
                    "remaining": len(available_moves(board)),
                }
            )

            total_nodes += counters["nodes"]
            total_time += elapsed

        else:
            # humano aleatório
            move = random_human_move(board)
            if move is None:
                break
            make_move(board, move, current)

            # registramos a jogada humana (sem nós nem tempo)
            per_move_records.append(
                {
                    "player": current,
                    "move": move,
                    "nodes": None,
                    "time": None,
                    "remaining": len(available_moves(board)),
                }
            )

        current = "O" if current == "X" else "X"

    final_result = game_result(board)
    moves_played = sum(1 for _ in [c for c in board if c != " "])

    return {
        "per_move": per_move_records,
        "result": final_result,
        "total_nodes": total_nodes,
        "total_time": total_time,
        "moves_played": moves_played,
    }


def play_interactive_and_record(ai_algorithm: str, ai_player: str) -> Dict[str, Any]:
    """Joga Humano x Computador no terminal (humano insere jogadas). Registra dados da IA.

    Retorna dicionário com per-move e estatísticas do jogo.
    """
    board = new_board()
    current = "X"

    per_move_records = []
    total_nodes = 0
    total_time = 0.0

    print("Modo Interativo: Humano x Computador")
    print(
        "Você será o humano — informe posições 1-9 quando for sua vez. Digite 'q' para desistir/encerrar."
    )

    while True:
        display(board)
        result = game_result(board)
        if result is not None:
            print("Resultado:", result)
            break

        if current == ai_player:
            print(f"IA ({ai_player}) decidindo com {ai_algorithm}...")
            if ai_algorithm == "minimax":
                move, counters, elapsed = best_move_minimax_count(board, ai_player)
            else:
                move, counters, elapsed = best_move_alphabeta_count(board, ai_player)

            if move is None:
                break

            make_move(board, move, ai_player)
            print(f"IA jogou na posição {move + 1}")

            per_move_records.append(
                {
                    "player": ai_player,
                    "move": move,
                    "nodes": counters["nodes"],
                    "time": elapsed,
                    "remaining": len(available_moves(board)),
                }
            )

            total_nodes += counters["nodes"]
            total_time += elapsed

        else:
            # vez do humano — pede input
            moves = available_moves(board)
            if not moves:
                break
            s = input("Sua vez. Digite posição (1-9) ou 'q' para sair: ").strip()
            if s.lower() == "q":
                print("Partida abortada pelo usuário.")
                break
            try:
                pos = int(s)
                idx = pos - 1
                if idx not in moves:
                    print("Movimento inválido — posição ocupada ou fora do intervalo.")
                    continue
                make_move(board, idx, current)
                per_move_records.append(
                    {
                        "player": current,
                        "move": idx,
                        "nodes": None,
                        "time": None,
                        "remaining": len(available_moves(board)),
                    }
                )
            except ValueError:
                print("Entrada inválida.")
                continue

        current = "O" if current == "X" else "X"

    final_result = game_result(board)
    moves_played = sum(1 for _ in [c for c in board if c != " "])

    return {
        "per_move": per_move_records,
        "result": final_result,
        "total_nodes": total_nodes,
        "total_time": total_time,
        "moves_played": moves_played,
    }


def run_experiments(
    num_games: int = 200,
    seed: int = 42,
    algorithms: List[str] = ("minimax", "alphabeta"),
) -> pd.DataFrame:
    """Roda várias partidas para cada algoritmo e agrega resultados em um DataFrame (modo batch simulado)."""
    random.seed(seed)
    rows = []

    for alg in algorithms:
        for game_i in range(num_games):
            # alterna posição da IA X/O para balancear
            ai_is_x = game_i % 2 == 0
            ai_player = "X" if ai_is_x else "O"
            data = simulate_one_game(alg, ai_player, seed=random.randint(0, 10_000_000))

            # converte per_move para várias linhas
            for idx, m in enumerate(data["per_move"]):
                rows.append(
                    {
                        "algorithm": alg,
                        "game": game_i,
                        "ai_player": ai_player,
                        "move_index": idx,
                        "player": m["player"],
                        "move": m["move"],
                        "nodes": m["nodes"],
                        "time": m["time"],
                        "remaining": m["remaining"],
                        "game_result": data["result"],
                        "total_nodes_game": data["total_nodes"],
                        "total_time_game": data["total_time"],
                        "moves_played": data["moves_played"],
                    }
                )

    df = pd.DataFrame(rows)
    return df


# ---------------------
# Funções para gerar os gráficos
# ---------------------


def summarize_and_plot(df: pd.DataFrame, out_prefix: str = "analysis") -> None:
    # Considera apenas jogadas da IA (nós/time não nulos)
    ia_moves = df[df["nodes"].notna()].copy()

    if ia_moves.empty:
        print("Nenhuma jogada da IA registrada — verifique os dados.")
        return

    # Estatísticas principais
    stats = {}
    for alg in ia_moves["algorithm"].unique():
        sub = ia_moves[ia_moves["algorithm"] == alg]
        nodes = sub["nodes"].dropna()
        times = sub["time"].dropna()
        total_nodes_per_game = (
            sub.groupby(["game"])["nodes"].sum()
            if "game" in sub.columns
            else pd.Series([sub["nodes"].sum()])
        )
        total_time_per_game = (
            sub.groupby(["game"])["time"].sum()
            if "game" in sub.columns
            else pd.Series([sub["time"].sum()])
        )
        results = (
            sub.groupby("game").first()["game_result"]
            if "game" in sub.columns
            else pd.Series([None])
        )

        stats[alg] = {
            "mean_nodes_per_move": float(nodes.mean()),
            "median_nodes_per_move": float(nodes.median()),
            "std_nodes_per_move": float(nodes.std()),
            "mean_time_per_move": float(times.mean()),
            "median_time_per_move": float(times.median()),
            "std_time_per_move": float(times.std()),
            "mean_total_nodes_per_game": float(total_nodes_per_game.mean()),
            "mean_total_time_per_game": float(total_time_per_game.mean()),
            "win_rate": (
                float((results == alg[0]).mean()) if not results.empty else float("nan")
            ),
            "draw_rate": (
                float((results == "Draw").mean()) if not results.empty else float("nan")
            ),
            "loss_rate": (
                float(
                    (results.notna() & (results != "Draw") & (results != alg[0])).mean()
                )
                if not results.empty
                else float("nan")
            ),
        }

    # --- Gráfico 1: Nós por jogada (boxplot) — atende objetivo (1)
    plt.figure(figsize=(8, 5))
    labels = list(ia_moves["algorithm"].unique())
    data_to_plot = [
        ia_moves[ia_moves["algorithm"] == alg]["nodes"].dropna() for alg in labels
    ]
    plt.boxplot(data_to_plot, labels=labels)
    plt.ylabel("Nós expandidos por jogada")
    plt.title("Distribuição de nós por jogada (IA)")
    plt.savefig(f"{out_prefix}_nodes_boxplot.png", bbox_inches="tight")
    plt.close()

    # --- Gráfico 2: Tempo por jogada (boxplot) — atende objetivo (1)
    plt.figure(figsize=(8, 5))
    data_to_plot_time = [
        ia_moves[ia_moves["algorithm"] == alg]["time"].dropna() for alg in labels
    ]
    plt.boxplot(data_to_plot_time, labels=labels)
    plt.ylabel("Tempo (s) por jogada")
    plt.title("Distribuição do tempo por jogada (IA)")
    plt.savefig(f"{out_prefix}_time_boxplot.png", bbox_inches="tight")
    plt.close()

    # --- Gráfico 3: Custo médio (nós) por jogo (barra comparativa) — atende objetivo (2)
    if "game" in ia_moves.columns:
        mean_nodes = (
            ia_moves.groupby(["algorithm", "game"])["nodes"]
            .sum()
            .groupby("algorithm")
            .mean()
        )
    else:
        mean_nodes = ia_moves.groupby("algorithm")["nodes"].sum()

    plt.figure(figsize=(8, 5))
    mean_nodes.plot(kind="bar")
    plt.ylabel("Média de nós por jogo")
    plt.title("Custo médio (nós) por jogo — comparação entre algoritmos")
    plt.savefig(f"{out_prefix}_mean_nodes_per_game.png", bbox_inches="tight")
    plt.close()

    # --- Gráfico 4: Distribuição do custo por jogo (boxplot de total_nodes por jogo)
    if "game" in ia_moves.columns:
        total_nodes_by_game = (
            ia_moves.groupby(["algorithm", "game"])["nodes"].sum().reset_index()
        )
        plt.figure(figsize=(8, 5))
        groups = [
            total_nodes_by_game[total_nodes_by_game["algorithm"] == alg]["nodes"]
            for alg in labels
        ]
        plt.boxplot(groups, labels=labels)
        plt.ylabel("Total de nós por jogo")
        plt.title("Distribuição do custo (nós) por jogo")
        plt.savefig(
            f"{out_prefix}_total_nodes_per_game_boxplot.png", bbox_inches="tight"
        )
        plt.close()

    # --- Gráfico 5: Tempo médio por jogo (comparativo)
    if "game" in ia_moves.columns:
        mean_time = (
            ia_moves.groupby(["algorithm", "game"])["time"]
            .sum()
            .groupby("algorithm")
            .mean()
        )
        plt.figure(figsize=(8, 5))
        mean_time.plot(kind="bar")
        plt.ylabel("Média de tempo (s) por jogo")
        plt.title("Tempo médio por jogo — comparação entre algoritmos")
        plt.savefig(f"{out_prefix}_mean_time_per_game.png", bbox_inches="tight")
        plt.close()

    # --- Gráfico 6: Comprimento da solução (número de jogadas por jogo) — custo da solução em termos de passos humanos+IA
    if "moves_played" in ia_moves.columns or "moves_played" in df.columns:
        # se o DataFrame tiver a coluna moves_played por jogo, agregamos; caso contrário, calculamos por jogo no batch mode
        try:
            moves_col = (
                ia_moves.groupby(["algorithm", "game"])
                .first()
                .reset_index()[["algorithm", "game"]]
            )
            # reconstrói um DataFrame de moves_played por jogo se disponível
            if "moves_played" in ia_moves.columns:
                moves_by_game = (
                    ia_moves.groupby(["algorithm", "game"])
                    .first()
                    .reset_index()[["algorithm", "game", "nodes"]]
                )
        except Exception:
            moves_by_game = None

    # Print resumo rápido no terminal (sem CSVs)
    print("Resumo rápido por algoritmo:")
    for alg, s in stats.items():
        print(f"Algoritmo: {alg}")
        print(f"  Média nós/jogada: {s['mean_nodes_per_move']:.1f}")
        print(f"  Média nós/jogo: {s['mean_total_nodes_per_game']:.1f}")
        print(f"  Média tempo/jogada (s): {s['mean_time_per_move']:.4f}")
        print(f"  Média tempo/jogo (s): {s['mean_total_time_per_game']:.4f}")
        print(
            f"  Win/Draw/Loss: {s['win_rate']:.2f} / {s['draw_rate']:.2f} / {s['loss_rate']:.2f}"
        )

    print("Gráficos gerados:")
    print(f"  {out_prefix}_nodes_boxplot.png")
    print(f"  {out_prefix}_time_boxplot.png")
    print(f"  {out_prefix}_mean_nodes_per_game.png")
    print(f"  {out_prefix}_total_nodes_per_game_boxplot.png")
    print(f"  {out_prefix}_mean_time_per_game.png")


# ---------------------
# Main (menu para escolher modo)
# ---------------------


def main():
    print("--- Análise: Jogo da Velha (Minimax vs Alfa-Beta) ---")
    print("Escolha o modo de execução:")
    print(
        "1 - Batch (simulado) — várias partidas com humano aleatório — gera gráficos comparativos"
    )
    print(
        "2 - Interativo (Humano x Computador) — você joga; o script mede IA em cada jogada e, ao final, gera gráficos"
    )
    choice = input("Escolha (1/2): ").strip()

    if choice == "1":
        try:
            n = int(input("Número de jogos por algoritmo (ex: 120): ").strip())
        except Exception:
            n = 120
        df = run_experiments(num_games=n, seed=123, algorithms=("minimax", "alphabeta"))
        summarize_and_plot(df, out_prefix="analysis")
        print("Batch concluído.")

    elif choice == "2":
        print("Escolha algoritmo para a IA: (1) Minimax  (2) Alfa-Beta")
        alg_choice = input("Algoritmo (1/2): ").strip()
        alg = "minimax" if alg_choice == "1" else "alphabeta"

        print("Deseja que a IA jogue como X (começa) ou O (vai segundo)?")
        player_choice = input("Escolha (X/O): ").strip().upper()
        if player_choice not in ("X", "O"):
            player_choice = "O"

        # Permite jogar múltiplas partidas interativas; acumula dados em lista
        all_rows = []
        game_index = 0
        while True:
            print(f"Iniciando partida interativa #{game_index}")
            data = play_interactive_and_record(alg, player_choice)

            # converte per_move em linhas compatíveis com summarize_and_plot
            for idx, m in enumerate(data["per_move"]):
                all_rows.append(
                    {
                        "algorithm": alg,
                        "game": game_index,
                        "ai_player": player_choice,
                        "move_index": idx,
                        "player": m["player"],
                        "move": m["move"],
                        "nodes": m["nodes"],
                        "time": m["time"],
                        "remaining": m["remaining"],
                        "game_result": data["result"],
                        "total_nodes_game": data["total_nodes"],
                        "total_time_game": data["total_time"],
                        "moves_played": data["moves_played"],
                    }
                )

            game_index += 1
            cont = (
                input("Deseja jogar outra partida interativa? (s/n): ").strip().lower()
            )
            if cont != "s":
                break

        if not all_rows:
            print("Nenhuma partida registrada.")
            return

        df = pd.DataFrame(all_rows)
        summarize_and_plot(df, out_prefix="analysis_interactive")
        print("Interativo concluído.")

    else:
        print("Escolha inválida — encerrando.")


if __name__ == "__main__":
    main()
