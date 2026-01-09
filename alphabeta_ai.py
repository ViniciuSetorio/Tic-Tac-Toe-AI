"""Implementação do Minimax com poda Alfa-Beta."""

from typing import Optional
import math
from game import Board, available_moves, make_move, undo_move, check_winner, is_full


def evaluate(board: Board, ai_player: str) -> int:
    winner = check_winner(board)
    if winner == ai_player:
        return 1
    elif winner is not None:
        return -1
    return 0


def minimax_ab(
    board: Board,
    current_player: str,
    ai_player: str,
    alpha: float,
    beta: float,
    depth: int = 0,
) -> int:
    winner = check_winner(board)
    if winner is not None:
        return evaluate(board, ai_player) * (10 - depth)

    if is_full(board):
        return 0

    opponent = "O" if current_player == "X" else "X"

    if current_player == ai_player:
        value = -math.inf
        for m in available_moves(board):
            make_move(board, m, current_player)
            value = max(
                value, minimax_ab(board, opponent, ai_player, alpha, beta, depth + 1)
            )
            undo_move(board, m)
            alpha = max(alpha, value)
            if alpha >= beta:
                break  # poda beta
        return value
    else:
        value = math.inf
        for m in available_moves(board):
            make_move(board, m, current_player)
            value = min(
                value, minimax_ab(board, opponent, ai_player, alpha, beta, depth + 1)
            )
            undo_move(board, m)
            beta = min(beta, value)
            if beta <= alpha:
                break  # poda alfa
        return value


def best_move_alphabeta(board: Board, ai_player: str) -> Optional[int]:
    moves = available_moves(board)
    if not moves:
        return None

    best_score = -math.inf
    best_move: Optional[int] = None
    alpha = -math.inf
    beta = math.inf
    opponent = "O" if ai_player == "X" else "X"

    for m in moves:
        make_move(board, m, ai_player)
        score = minimax_ab(board, opponent, ai_player, alpha, beta)
        undo_move(board, m)
        if score > best_score:
            best_score = score
            best_move = m
        alpha = max(alpha, best_score)

    return best_move
