"""Pure, immutable Connect Four game rules.

The bottom row has index 0. A board stores cells row-by-row, and player values
are +1 and -1. Immutability makes states safe dictionary keys for search and RL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

ROWS = 6
COLS = 7
CONNECT = 4
EMPTY = 0
PLAYER_ONE = 1
PLAYER_TWO = -1
# Each row has one padding bit to prevent wraparound when testing lines.
_CELL_BITS = tuple(1 << ((COLS + 1) * row + col) for row in range(ROWS) for col in range(COLS))
_WIN_SHIFTS = (1, COLS + 1, COLS, COLS + 2)


@dataclass(frozen=True, slots=True)
class Board:
    cells: tuple[int, ...] = (EMPTY,) * (ROWS * COLS)

    _one: int = field(init=False, repr=False, compare=False)
    _two: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(self.cells) != ROWS * COLS:
            raise ValueError(f"board requires {ROWS * COLS} cells")
        if any(cell not in (EMPTY, PLAYER_ONE, PLAYER_TWO) for cell in self.cells):
            raise ValueError("cells must be -1, 0, or 1")
        object.__setattr__(self, "_one", sum(bit for piece, bit in zip(self.cells, _CELL_BITS) if piece == PLAYER_ONE))
        object.__setattr__(self, "_two", sum(bit for piece, bit in zip(self.cells, _CELL_BITS) if piece == PLAYER_TWO))

    @staticmethod
    def from_rows(rows_top_to_bottom: Iterable[Iterable[int]]) -> "Board":
        rows = [tuple(row) for row in rows_top_to_bottom]
        if len(rows) != ROWS or any(len(row) != COLS for row in rows):
            raise ValueError(f"expected {ROWS} rows of {COLS} cells")
        return Board(tuple(cell for row in reversed(rows) for cell in row))

    def at(self, row: int, col: int) -> int:
        return self.cells[row * COLS + col]

    def legal_moves(self) -> tuple[int, ...]:
        return tuple(col for col in range(COLS) if self.at(ROWS - 1, col) == EMPTY)

    def drop(self, column: int, player: int) -> "Board":
        if player not in (PLAYER_ONE, PLAYER_TWO):
            raise ValueError("player must be 1 or -1")
        if not 0 <= column < COLS:
            raise ValueError(f"column must be between 0 and {COLS - 1}")
        for row in range(ROWS):
            index = row * COLS + column
            if self.cells[index] == EMPTY:
                result = object.__new__(Board)
                bit = _CELL_BITS[index]
                object.__setattr__(result, "cells", self.cells[:index] + (player,) + self.cells[index + 1:])
                object.__setattr__(result, "_one", self._one | bit if player == PLAYER_ONE else self._one)
                object.__setattr__(result, "_two", self._two | bit if player == PLAYER_TWO else self._two)
                return result
        raise ValueError(f"column {column} is full")

    def winner(self) -> int:
        winners = []
        for player, bits in ((PLAYER_ONE, self._one), (PLAYER_TWO, self._two)):
            for shift in _WIN_SHIFTS:
                pairs = bits & (bits >> shift)
                if pairs & (pairs >> (2 * shift)):
                    winners.append(player)
                    break
        if len(winners) < 2:
            return winners[0] if winners else EMPTY
        # Manually constructed boards can have two winners. Keep scan order.
        for row in range(ROWS):
            for col in range(COLS):
                player = self.at(row, col)
                if player == EMPTY:
                    continue
                for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
                    if (0 <= row + 3 * dr < ROWS and 0 <= col + 3 * dc < COLS
                            and all(self.at(row + i * dr, col + i * dc) == player for i in range(1, 4))):
                        return player
        return EMPTY

    def is_full(self) -> bool:
        return all(self.at(ROWS - 1, col) != EMPTY for col in range(COLS))

    def is_terminal(self) -> bool:
        return self.winner() != EMPTY or self.is_full()

    def mirrored(self) -> "Board":
        return Board(
            tuple(
                self.at(row, COLS - 1 - col)
                for row in range(ROWS)
                for col in range(COLS)
            )
        )

    def normalized(self, player: int) -> tuple[int, ...]:
        """Return cells from ``player``'s perspective (+1 means self)."""
        if player not in (PLAYER_ONE, PLAYER_TWO):
            raise ValueError("player must be 1 or -1")
        return tuple(cell * player for cell in self.cells)

    def render(self) -> str:
        symbols = {EMPTY: ".", PLAYER_ONE: "X", PLAYER_TWO: "O"}
        lines = [
            " ".join(symbols[self.at(row, col)] for col in range(COLS))
            for row in range(ROWS - 1, -1, -1)
        ]
        lines.append(" ".join(str(col + 1) for col in range(COLS)))
        return "\n".join(lines)
