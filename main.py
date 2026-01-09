"""Interface de terminal: Humano x Computador e Computador x Computador."""

import time
from typing import Optional
from game import new_board, display, available_moves, make_move, game_result
from minimax_ai import best_move_minimax
from alphabeta_ai import best_move_alphabeta


def choose_algorithm(prompt_text: str) -> str:
    while True:
        s = input(prompt_text + " (1) Minimax (2) Alfa-Beta : ").strip()
        if s in ("1", "2"):
            return "minimax" if s == "1" else "alphabeta"
        print("Escolha inválida.")


def human_move(board, human_player):
    while True:
        try:
            pos = int(input("Digite a posição (1-9): "))
            idx = pos - 1
            if idx not in available_moves(board):
                print("Movimento inválido.")
                continue
            make_move(board, idx, human_player)
            break
        except ValueError:
            print("Entrada inválida.")


def computer_move(board, ai_player, algorithm: str) -> Optional[int]:
    print(f"Computador ({ai_player}) usando {algorithm}...")
    if algorithm == "minimax":
        move = best_move_minimax(board, ai_player)
    else:
        move = best_move_alphabeta(board, ai_player)

    if move is not None:
        make_move(board, move, ai_player)
        print(f"Jogada: {move + 1}")
    return move


def play_human_vs_computer():
    board = new_board()
    algo = choose_algorithm("Escolha o algoritmo para o computador")
    while True:
        sym = input("Deseja ser X (começa) ou O (vai segundo)? [X/O]: ").strip().upper()
        if sym in ("X", "O"):
            human = sym
            break
        print("Escolha inválida.")
    computer = "O" if human == "X" else "X"

    current = "X"
    while True:
        display(board)
        result = game_result(board)
        if result is not None:
            if result == "Draw":
                print("Empate!")
            else:
                print(f"Vencedor: {result}")
            break

        if current == human:
            print("Sua vez.")
            human_move(board, human)
        else:
            computer_move(board, computer, algo)

        current = "O" if current == "X" else "X"


def play_computer_vs_computer():
    board = new_board()
    algo_x = choose_algorithm("Algoritmo do X")
    algo_o = choose_algorithm("Algoritmo do O")
    current = "X"

    while True:
        display(board)
        result = game_result(board)
        if result is not None:
            print("Empate!" if result == "Draw" else f"Vencedor: {result}")
            break

        print(f"\nVez do jogador {current}")
        if current == "X":
            computer_move(board, "X", algo_x)
        else:
            computer_move(board, "O", algo_o)

        current = "O" if current == "X" else "X"
        time.sleep(0.3)


def main():
    print("--- Jogo da Velha ---")
    while True:
        print("\nModos: (1) Humano x Computador (2) Computador x Computador (0) Sair")
        s = input("Escolha o modo: ").strip()
        if s == "1":
            play_human_vs_computer()
        elif s == "2":
            play_computer_vs_computer()
        elif s == "0":
            print("Saindo...")
            break
        else:
            print("Opção inválida.")


if __name__ == "__main__":
    main()
