"""Implementação do Minimax (força bruta) para o Jogo da Velha."""

from typing import Optional
import math
from game import Board, available_moves, make_move, undo_move, check_winner, is_full


def evaluate(board: Board, ai_player: str) -> int:
    """Avaliação terminal: +1 vitória da IA, -1 derrota, 0 empate."""
    winner = check_winner(board)
    if winner == ai_player:
        return 1
    elif winner is not None:
        return -1
    return 0


def minimax(board: Board, current_player: str, ai_player: str, depth: int = 0) -> int:
    winner = check_winner(board)
    if winner is not None:
        return evaluate(board, ai_player) * (10 - depth)

    if is_full(board):
        return 0

    opponent = "O" if current_player == "X" else "X"

    if current_player == ai_player:
        best = -math.inf
        for m in available_moves(board):
            make_move(board, m, current_player)
            score = minimax(board, opponent, ai_player, depth + 1)
            undo_move(board, m)
            best = max(best, score)
        return best
    else:
        best = math.inf
        for m in available_moves(board):
            make_move(board, m, current_player)
            score = minimax(board, opponent, ai_player, depth + 1)
            undo_move(board, m)
            best = min(best, score)
        return best


def best_move_minimax(board: Board, ai_player: str) -> Optional[int]:
    moves = available_moves(board)
    if not moves:
        return None

    best_score = -math.inf
    best_move: Optional[int] = None
    opponent = "O" if ai_player == "X" else "X"

    for m in moves:
        make_move(board, m, ai_player)
        score = minimax(board, opponent, ai_player)
        undo_move(board, m)
        if score > best_score:
            best_score = score
            best_move = m

    return best_move
