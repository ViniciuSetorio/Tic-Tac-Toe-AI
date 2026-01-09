"""Módulo com a lógica do tabuleiro e regras do jogo."""

from typing import List, Optional

Board = List[str]  # lista de 9 posições: 'X', 'O' ou ' '


def new_board() -> Board:
    """Cria um tabuleiro vazio."""
    return [" " for _ in range(9)]


def display(board: Board) -> None:
    """Exibe o tabuleiro no terminal com posições 1-9."""
    template = "{0} | {1} | {2}\n---------\n{3} | {4} | {5}\n---------\n{6} | {7} | {8}"
    vals = [c if c != " " else str(i + 1) for i, c in enumerate(board)]
    print(template.format(*vals))


def available_moves(board: Board) -> List[int]:
    """Retorna a lista de índices (0-8) livres no tabuleiro."""
    return [i for i, v in enumerate(board) if v == " "]


def make_move(board: Board, index: int, player: str) -> None:
    """Faz a jogada no tabuleiro (modifica a lista)."""
    if board[index] != " ":
        raise ValueError("Casa já ocupada")
    board[index] = player


def undo_move(board: Board, index: int) -> None:
    """Desfaz a jogada (útil para simulações)."""
    board[index] = " "


def check_winner(board: Board) -> Optional[str]:
    """Retorna 'X' ou 'O' se houver vencedor, caso contrário None."""
    lines = (
        (0, 1, 2),
        (3, 4, 5),
        (6, 7, 8),
        (0, 3, 6),
        (1, 4, 7),
        (2, 5, 8),
        (0, 4, 8),
        (2, 4, 6),
    )
    for a, b, c in lines:
        if board[a] == board[b] == board[c] and board[a] != " ":
            return board[a]
    return None


def is_full(board: Board) -> bool:
    """Retorna True se o tabuleiro estiver cheio (sem casas vazias)."""
    return all(cell != " " for cell in board)


def game_result(board: Board) -> Optional[str]:
    """Retorna 'X' ou 'O' se houver vencedor, 'Draw' se empate, ou None se jogo não finalizado."""
    winner = check_winner(board)
    if winner:
        return winner
    if is_full(board):
        return "Draw"
    return None
