"""
Connect Four AI Tournament GUI

GUI front-end that mirrors the behaviour of connect_four_tournament_cli.py,
including support for RL agents with persistent weights, multiple start
strategies and early stop.

Requires:
    connect_four_ai.py
    connect_four_agents.py
"""

from __future__ import annotations

import random
import tkinter as tk
from tkinter import messagebox
from typing import Callable, Dict, Optional, List

from connect_four_ai import (
    create_board,
    drop_piece,
    get_next_open_row,
    winning_move,          # must return list of 4 (row, col) or False
    get_valid_locations,
    ROWS,
    COLUMNS,
    PLAYER_PIECE,
    AI_PIECE,
)

from connect_four_agents import AGENT_MAP, update_rl_weights, reset_rl_weights, update_nn_weights, reset_nn_weights


class TournamentGUI:
    CELL_SIZE = 60
    PIECE_MARGIN = 8

    def __init__(self, master: tk.Tk) -> None:
        self.master = master
        self.master.title("Connect Four Tournament")

        # Game / tournament state
        self.board: list[list[int]] = create_board()
        self.running: bool = False
        self.num_games: int = 1
        self.current_game: int = 0
        self.bot1_starts: bool = True
        self.current_turn: int = 0  # 0 => Bot1, 1 => Bot2
        self.wins1 = 0
        self.wins2 = 0
        self.draws = 0

        # Agent names
        self.bot1_name: str = list(AGENT_MAP.keys())[0]
        self.bot2_name: str = list(AGENT_MAP.keys())[0]

        # Control variables
        self.show_board_var = tk.BooleanVar(value=False)

        self.alg1_var = tk.StringVar(value=list(AGENT_MAP.keys())[0])
        self.alg2_var = tk.StringVar(value=list(AGENT_MAP.keys())[0])

        # Minimax params
        self.depth1_var = tk.IntVar(value=4)
        self.depth2_var = tk.IntVar(value=4)

        # Monte Carlo params
        self.playouts1_var = tk.IntVar(value=50)
        self.playouts2_var = tk.IntVar(value=50)

        # RL params (per bot)
        self.rl1_weight_var = tk.StringVar(value="rl_weights_bot1.json")
        self.rl1_epsilon_var = tk.DoubleVar(value=0.2)
        self.rl1_alpha_var = tk.DoubleVar(value=0.1)
        self.rl1_win_var = tk.DoubleVar(value=1.0)
        self.rl1_loss_var = tk.DoubleVar(value=-1.0)
        self.rl1_draw_var = tk.DoubleVar(value=0.0)

        self.rl2_weight_var = tk.StringVar(value="rl_weights_bot2.json")
        self.rl2_epsilon_var = tk.DoubleVar(value=0.2)
        self.rl2_alpha_var = tk.DoubleVar(value=0.1)
        self.rl2_win_var = tk.DoubleVar(value=1.0)
        self.rl2_loss_var = tk.DoubleVar(value=-1.0)
        self.rl2_draw_var = tk.DoubleVar(value=0.0)

        # NN params (per bot)
        self.nn1_weight_var = tk.StringVar(value="nn_weights_bot1.json")
        self.nn1_epsilon_var = tk.DoubleVar(value=0.1)
        self.nn1_lr_var = tk.DoubleVar(value=0.001)
        self.nn1_gamma_var = tk.DoubleVar(value=0.95)
        self.nn1_win_var = tk.DoubleVar(value=1.0)
        self.nn1_loss_var = tk.DoubleVar(value=-1.0)
        self.nn1_draw_var = tk.DoubleVar(value=0.0)

        self.nn2_weight_var = tk.StringVar(value="nn_weights_bot2.json")
        self.nn2_epsilon_var = tk.DoubleVar(value=0.1)
        self.nn2_lr_var = tk.DoubleVar(value=0.001)
        self.nn2_gamma_var = tk.DoubleVar(value=0.95)
        self.nn2_win_var = tk.DoubleVar(value=1.0)
        self.nn2_loss_var = tk.DoubleVar(value=-1.0)
        self.nn2_draw_var = tk.DoubleVar(value=0.0)

        # Tournament settings
        self.games_var = tk.IntVar(value=10)

        # Start strategy (like CLI)
        self.start_strategy_var = tk.StringVar(value="alternate")
        self.every_n_var = tk.IntVar(value=1)

        # For human interaction:
        #   0 -> Bot1 (red) is human
        #   1 -> Bot2 (yellow) is human
        #   "both" -> both players are human
        #   None -> AI vs AI
        self.human_side: Optional[int | str] = None

        # Per-game RL move lists
        self.moves1: List[int] = []
        self.moves2: List[int] = []

        # Param widgets we show/hide
        self.param_widgets1: Dict[str, tk.Widget] = {}
        self.param_widgets2: Dict[str, tk.Widget] = {}

        self._build_ui()
        self.draw_board()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        # Two-column main layout
        main_frame = tk.Frame(self.master)
        main_frame.pack(fill="both", expand=True)

        controls_frame = tk.Frame(main_frame)
        controls_frame.pack(side=tk.LEFT, padx=10, pady=10, anchor="n")

        right_frame = tk.Frame(main_frame)
        right_frame.pack(side=tk.RIGHT, padx=10, pady=10, fill="both", expand=True)

        # ---------- Bot 1 ----------
        bot1_frame = tk.LabelFrame(controls_frame, text="Bot 1")
        bot1_frame.pack(side=tk.TOP, padx=5, pady=5, anchor="n", fill="x")

        tk.Label(bot1_frame, text="Algorithm:").grid(row=0, column=0, sticky="w")
        tk.OptionMenu(
            bot1_frame,
            self.alg1_var,
            *AGENT_MAP.keys(),
            command=lambda _: self._update_params(1),
        ).grid(row=0, column=1, sticky="w")

        tk.Label(bot1_frame, text="Depth:").grid(row=1, column=0, sticky="w")
        depth1_spin = tk.Spinbox(
            bot1_frame, from_=1, to=7, width=5, textvariable=self.depth1_var
        )
        depth1_spin.grid(row=1, column=1, sticky="w")
        self.param_widgets1["depth"] = depth1_spin

        tk.Label(bot1_frame, text="Playouts:").grid(row=2, column=0, sticky="w")
        playout1_spin = tk.Spinbox(
            bot1_frame, from_=1, to=1000, width=5, textvariable=self.playouts1_var
        )
        playout1_spin.grid(row=2, column=1, sticky="w")
        self.param_widgets1["n_playouts"] = playout1_spin

        rl1_frame = tk.LabelFrame(bot1_frame, text="RL params")
        rl1_frame.grid(row=3, column=0, columnspan=2, sticky="we", pady=(4, 0))
        self.param_widgets1["rl_frame"] = rl1_frame

        tk.Label(rl1_frame, text="Weights file:").grid(row=0, column=0, sticky="w")
        tk.Entry(rl1_frame, width=16, textvariable=self.rl1_weight_var).grid(
            row=0, column=1, sticky="w"
        )

        tk.Label(rl1_frame, text="ε (explore):").grid(row=1, column=0, sticky="w")
        tk.Spinbox(
            rl1_frame,
            from_=0.0,
            to=1.0,
            increment=0.05,
            width=6,
            textvariable=self.rl1_epsilon_var,
        ).grid(row=1, column=1, sticky="w")

        tk.Label(rl1_frame, text="α (learn rate):").grid(row=2, column=0, sticky="w")
        tk.Spinbox(
            rl1_frame,
            from_=0.0,
            to=1.0,
            increment=0.05,
            width=6,
            textvariable=self.rl1_alpha_var,
        ).grid(row=2, column=1, sticky="w")

        tk.Label(rl1_frame, text="Win reward:").grid(row=3, column=0, sticky="w")
        tk.Spinbox(
            rl1_frame,
            from_=-5.0,
            to=5.0,
            increment=0.5,
            width=6,
            textvariable=self.rl1_win_var,
        ).grid(row=3, column=1, sticky="w")

        tk.Label(rl1_frame, text="Loss penalty:").grid(row=4, column=0, sticky="w")
        tk.Spinbox(
            rl1_frame,
            from_=-5.0,
            to=5.0,
            increment=0.5,
            width=6,
            textvariable=self.rl1_loss_var,
        ).grid(row=4, column=1, sticky="w")

        tk.Label(rl1_frame, text="Draw reward:").grid(row=5, column=0, sticky="w")
        tk.Spinbox(
            rl1_frame,
            from_=-5.0,
            to=5.0,
            increment=0.5,
            width=6,
            textvariable=self.rl1_draw_var,
        ).grid(row=5, column=1, sticky="w")

        tk.Button(
            rl1_frame,
            text="Reset weights",
            command=lambda: self._reset_rl(1),
        ).grid(row=6, column=0, columnspan=2, pady=(4, 0))

        # NN params for Bot 1
        nn1_frame = tk.LabelFrame(bot1_frame, text="NN params")
        nn1_frame.grid(row=4, column=0, columnspan=2, sticky="we", pady=(4, 0))
        self.param_widgets1["nn_frame"] = nn1_frame

        tk.Label(nn1_frame, text="Weights file:").grid(row=0, column=0, sticky="w")
        tk.Entry(nn1_frame, width=16, textvariable=self.nn1_weight_var).grid(
            row=0, column=1, sticky="w"
        )

        tk.Label(nn1_frame, text="ε (explore):").grid(row=1, column=0, sticky="w")
        tk.Spinbox(
            nn1_frame,
            from_=0.0,
            to=1.0,
            increment=0.05,
            width=6,
            textvariable=self.nn1_epsilon_var,
        ).grid(row=1, column=1, sticky="w")

        tk.Label(nn1_frame, text="Learning rate:").grid(row=2, column=0, sticky="w")
        tk.Spinbox(
            nn1_frame,
            from_=0.0001,
            to=0.1,
            increment=0.001,
            width=6,
            textvariable=self.nn1_lr_var,
        ).grid(row=2, column=1, sticky="w")

        tk.Label(nn1_frame, text="γ (discount):").grid(row=3, column=0, sticky="w")
        tk.Spinbox(
            nn1_frame,
            from_=0.0,
            to=1.0,
            increment=0.05,
            width=6,
            textvariable=self.nn1_gamma_var,
        ).grid(row=3, column=1, sticky="w")

        tk.Label(nn1_frame, text="Win reward:").grid(row=4, column=0, sticky="w")
        tk.Spinbox(
            nn1_frame,
            from_=-5.0,
            to=5.0,
            increment=0.5,
            width=6,
            textvariable=self.nn1_win_var,
        ).grid(row=4, column=1, sticky="w")

        tk.Label(nn1_frame, text="Loss penalty:").grid(row=5, column=0, sticky="w")
        tk.Spinbox(
            nn1_frame,
            from_=-5.0,
            to=5.0,
            increment=0.5,
            width=6,
            textvariable=self.nn1_loss_var,
        ).grid(row=5, column=1, sticky="w")

        tk.Label(nn1_frame, text="Draw reward:").grid(row=6, column=0, sticky="w")
        tk.Spinbox(
            nn1_frame,
            from_=-5.0,
            to=5.0,
            increment=0.5,
            width=6,
            textvariable=self.nn1_draw_var,
        ).grid(row=6, column=1, sticky="w")

        tk.Button(
            nn1_frame,
            text="Reset weights",
            command=lambda: self._reset_nn(1),
        ).grid(row=7, column=0, columnspan=2, pady=(4, 0))

        # ---------- Bot 2 ----------
        bot2_frame = tk.LabelFrame(controls_frame, text="Bot 2")
        bot2_frame.pack(side=tk.TOP, padx=5, pady=5, anchor="n", fill="x")

        tk.Label(bot2_frame, text="Algorithm:").grid(row=0, column=0, sticky="w")
        tk.OptionMenu(
            bot2_frame,
            self.alg2_var,
            *AGENT_MAP.keys(),
            command=lambda _: self._update_params(2),
        ).grid(row=0, column=1, sticky="w")

        tk.Label(bot2_frame, text="Depth:").grid(row=1, column=0, sticky="w")
        depth2_spin = tk.Spinbox(
            bot2_frame, from_=1, to=7, width=5, textvariable=self.depth2_var
        )
        depth2_spin.grid(row=1, column=1, sticky="w")
        self.param_widgets2["depth"] = depth2_spin

        tk.Label(bot2_frame, text="Playouts:").grid(row=2, column=0, sticky="w")
        playout2_spin = tk.Spinbox(
            bot2_frame, from_=1, to=1000, width=5, textvariable=self.playouts2_var
        )
        playout2_spin.grid(row=2, column=1, sticky="w")
        self.param_widgets2["n_playouts"] = playout2_spin

        rl2_frame = tk.LabelFrame(bot2_frame, text="RL params")
        rl2_frame.grid(row=3, column=0, columnspan=2, sticky="we", pady=(4, 0))
        self.param_widgets2["rl_frame"] = rl2_frame

        tk.Label(rl2_frame, text="Weights file:").grid(row=0, column=0, sticky="w")
        tk.Entry(rl2_frame, width=16, textvariable=self.rl2_weight_var).grid(
            row=0, column=1, sticky="w"
        )

        tk.Label(rl2_frame, text="ε (explore):").grid(row=1, column=0, sticky="w")
        tk.Spinbox(
            rl2_frame,
            from_=0.0,
            to=1.0,
            increment=0.05,
            width=6,
            textvariable=self.rl2_epsilon_var,
        ).grid(row=1, column=1, sticky="w")

        tk.Label(rl2_frame, text="α (learn rate):").grid(row=2, column=0, sticky="w")
        tk.Spinbox(
            rl2_frame,
            from_=0.0,
            to=1.0,
            increment=0.05,
            width=6,
            textvariable=self.rl2_alpha_var,
        ).grid(row=2, column=1, sticky="w")

        tk.Label(rl2_frame, text="Win reward:").grid(row=3, column=0, sticky="w")
        tk.Spinbox(
            rl2_frame,
            from_=-5.0,
            to=5.0,
            increment=0.5,
            width=6,
            textvariable=self.rl2_win_var,
        ).grid(row=3, column=1, sticky="w")

        tk.Label(rl2_frame, text="Loss penalty:").grid(row=4, column=0, sticky="w")
        tk.Spinbox(
            rl2_frame,
            from_=-5.0,
            to=5.0,
            increment=0.5,
            width=6,
            textvariable=self.rl2_loss_var,
        ).grid(row=4, column=1, sticky="w")

        tk.Label(rl2_frame, text="Draw reward:").grid(row=5, column=0, sticky="w")
        tk.Spinbox(
            rl2_frame,
            from_=-5.0,
            to=5.0,
            increment=0.5,
            width=6,
            textvariable=self.rl2_draw_var,
        ).grid(row=5, column=1, sticky="w")

        tk.Button(
            rl2_frame,
            text="Reset weights",
            command=lambda: self._reset_rl(2),
        ).grid(row=6, column=0, columnspan=2, pady=(4, 0))

        # NN params for Bot 2
        nn2_frame = tk.LabelFrame(bot2_frame, text="NN params")
        nn2_frame.grid(row=4, column=0, columnspan=2, sticky="we", pady=(4, 0))
        self.param_widgets2["nn_frame"] = nn2_frame

        tk.Label(nn2_frame, text="Weights file:").grid(row=0, column=0, sticky="w")
        tk.Entry(nn2_frame, width=16, textvariable=self.nn2_weight_var).grid(
            row=0, column=1, sticky="w"
        )

        tk.Label(nn2_frame, text="ε (explore):").grid(row=1, column=0, sticky="w")
        tk.Spinbox(
            nn2_frame,
            from_=0.0,
            to=1.0,
            increment=0.05,
            width=6,
            textvariable=self.nn2_epsilon_var,
        ).grid(row=1, column=1, sticky="w")

        tk.Label(nn2_frame, text="Learning rate:").grid(row=2, column=0, sticky="w")
        tk.Spinbox(
            nn2_frame,
            from_=0.0001,
            to=0.1,
            increment=0.001,
            width=6,
            textvariable=self.nn2_lr_var,
        ).grid(row=2, column=1, sticky="w")

        tk.Label(nn2_frame, text="γ (discount):").grid(row=3, column=0, sticky="w")
        tk.Spinbox(
            nn2_frame,
            from_=0.0,
            to=1.0,
            increment=0.05,
            width=6,
            textvariable=self.nn2_gamma_var,
        ).grid(row=3, column=1, sticky="w")

        tk.Label(nn2_frame, text="Win reward:").grid(row=4, column=0, sticky="w")
        tk.Spinbox(
            nn2_frame,
            from_=-5.0,
            to=5.0,
            increment=0.5,
            width=6,
            textvariable=self.nn2_win_var,
        ).grid(row=4, column=1, sticky="w")

        tk.Label(nn2_frame, text="Loss penalty:").grid(row=5, column=0, sticky="w")
        tk.Spinbox(
            nn2_frame,
            from_=-5.0,
            to=5.0,
            increment=0.5,
            width=6,
            textvariable=self.nn2_loss_var,
        ).grid(row=5, column=1, sticky="w")

        tk.Label(nn2_frame, text="Draw reward:").grid(row=6, column=0, sticky="w")
        tk.Spinbox(
            nn2_frame,
            from_=-5.0,
            to=5.0,
            increment=0.5,
            width=6,
            textvariable=self.nn2_draw_var,
        ).grid(row=6, column=1, sticky="w")

        tk.Button(
            nn2_frame,
            text="Reset weights",
            command=lambda: self._reset_nn(2),
        ).grid(row=7, column=0, columnspan=2, pady=(4, 0))

        # ---------- Tournament settings ----------
        settings_frame = tk.LabelFrame(controls_frame, text="Tournament settings")
        settings_frame.pack(side=tk.TOP, padx=5, pady=5, anchor="n", fill="x")

        tk.Label(settings_frame, text="Games:").grid(row=0, column=0, sticky="w")
        tk.Spinbox(
            settings_frame,
            from_=1,
            to=1000,
            width=7,
            textvariable=self.games_var,
        ).grid(row=0, column=1, sticky="w")

        tk.Checkbutton(
            settings_frame,
            text="Show board each move",
            variable=self.show_board_var,
        ).grid(row=1, column=0, columnspan=2, sticky="w")

        tk.Label(settings_frame, text="Start strategy:").grid(
            row=2, column=0, sticky="w"
        )
        tk.OptionMenu(
            settings_frame,
            self.start_strategy_var,
            "alternate",
            "random",
            "fixed_bot1",
            "fixed_bot2",
            "every_n",
        ).grid(row=2, column=1, sticky="w")

        tk.Label(settings_frame, text="every n:").grid(row=3, column=0, sticky="w")
        tk.Spinbox(
            settings_frame,
            from_=1,
            to=50,
            width=5,
            textvariable=self.every_n_var,
        ).grid(row=3, column=1, sticky="w")

        tk.Button(settings_frame, text="Run", command=self.start_tournament).grid(
            row=4, column=0, pady=(6, 0), sticky="we"
        )
        tk.Button(settings_frame, text="Stop", command=self.stop_tournament).grid(
            row=4, column=1, pady=(6, 0), sticky="we"
        )

        # ---------- Right side: board + log ----------
        self.canvas = tk.Canvas(
            right_frame,
            width=COLUMNS * self.CELL_SIZE,
            height=ROWS * self.CELL_SIZE,
            bg="blue",
        )
        self.canvas.pack(side=tk.TOP, pady=(0, 5))
        self.canvas.bind("<Button-1>", self._handle_click)

        text_frame = tk.Frame(right_frame)
        text_frame.pack(side=tk.TOP, fill="both", expand=True)

        scrollbar = tk.Scrollbar(text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.text = tk.Text(
            text_frame, width=60, height=10, yscrollcommand=scrollbar.set
        )
        self.text.pack(side=tk.LEFT, fill="both", expand=True)
        scrollbar.config(command=self.text.yview)

        self.text.insert(tk.END, "Results will appear here.\n")

        # Initial visibility
        self._update_params(1)
        self._update_params(2)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _reset_rl(self, bot_num: int) -> None:
        if bot_num == 1:
            filename = self.rl1_weight_var.get()
        else:
            filename = self.rl2_weight_var.get()
        reset_rl_weights(filename)
        messagebox.showinfo("RL reset", f"Reset RL weights file: {filename}")

    def _reset_nn(self, bot_num: int) -> None:
        if bot_num == 1:
            filename = self.nn1_weight_var.get()
        else:
            filename = self.nn2_weight_var.get()
        reset_nn_weights(filename)
        messagebox.showinfo("NN reset", f"Reset NN weights file: {filename}")

    def _update_params(self, bot_num: int) -> None:
        if bot_num == 1:
            alg_name = self.alg1_var.get()
            widgets = self.param_widgets1
        else:
            alg_name = self.alg2_var.get()
            widgets = self.param_widgets2

        for widget in widgets.values():
            widget.grid_remove()

        if alg_name == "minimax":
            widgets["depth"].grid()
        elif alg_name == "montecarlo":
            widgets["n_playouts"].grid()
        elif alg_name == "rl":
            widgets["rl_frame"].grid()
        elif alg_name == "nn":
            widgets["nn_frame"].grid()

    def log(self, msg: str) -> None:
        self.text.insert(tk.END, msg + "\n")
        self.text.see(tk.END)
        self.text.update_idletasks()

    def _highlight_winning_line(self, line: List[tuple[int, int]]) -> None:
        """Temporarily color the winning 4 pieces black (on top)."""
        for (r, c) in line:
            x0 = c * self.CELL_SIZE
            y0 = (ROWS - 1 - r) * self.CELL_SIZE
            x1 = x0 + self.CELL_SIZE
            y1 = y0 + self.CELL_SIZE

            cx = (x0 + x1) / 2
            cy = (y0 + y1) / 2
            radius = self.CELL_SIZE / 2 - self.PIECE_MARGIN

            self.canvas.create_oval(
                cx - radius,
                cy - radius,
                cx + radius,
                cy + radius,
                fill="black",
                outline="black",
                tags="highlight",
            )

        # Remove after delay (returning board to normal)
        self.master.after(800, lambda: self.canvas.delete("highlight"))

    def draw_board(self) -> None:
        self.canvas.delete("all")
        for r in range(ROWS):
            for c in range(COLUMNS):
                x0 = c * self.CELL_SIZE
                y0 = (ROWS - 1 - r) * self.CELL_SIZE
                x1 = x0 + self.CELL_SIZE
                y1 = y0 + self.CELL_SIZE
                self.canvas.create_rectangle(x0, y0, x1, y1, fill="blue", outline="black")
                piece = self.board[r][c]
                if piece == AI_PIECE:
                    colour = "red"
                elif piece == PLAYER_PIECE:
                    colour = "yellow"
                else:
                    colour = "white"
                cx = (x0 + x1) / 2
                cy = (y0 + y1) / 2
                radius = self.CELL_SIZE / 2 - self.PIECE_MARGIN
                self.canvas.create_oval(
                    cx - radius,
                    cy - radius,
                    cx + radius,
                    cy + radius,
                    fill=colour,
                    outline="black",
                )

    def reset_board(self) -> None:
        self.board = create_board()
        self.draw_board()

    # ------------------------------------------------------------------
    # Tournament control
    # ------------------------------------------------------------------
    def stop_tournament(self) -> None:
        if self.running:
            self.running = False
            self._finish_tournament()

    def start_tournament(self) -> None:
        if self.running:
            return

        alg1 = self.alg1_var.get()
        alg2 = self.alg2_var.get()
        self.bot1_name = alg1
        self.bot2_name = alg2

        # Human involvement
        if alg1 == "human" and alg2 == "human":
            self.human_side = "both"
        elif alg1 == "human":
            self.human_side = 0
        elif alg2 == "human":
            self.human_side = 1
        else:
            self.human_side = None

        # Params
        self.agent1_params: Dict[str, float] = {}
        self.agent2_params: Dict[str, float] = {}
        if alg1 == "minimax":
            self.agent1_params["depth"] = max(1, self.depth1_var.get())
        elif alg1 == "montecarlo":
            self.agent1_params["n_playouts"] = max(1, self.playouts1_var.get())
        elif alg1 == "rl":
            self.agent1_params.update(
                {
                    "weight_file": self.rl1_weight_var.get(),
                    "epsilon": float(self.rl1_epsilon_var.get()),
                    "alpha": float(self.rl1_alpha_var.get()),
                    "win_reward": float(self.rl1_win_var.get()),
                    "loss_penalty": float(self.rl1_loss_var.get()),
                    "draw_reward": float(self.rl1_draw_var.get()),
                }
            )
        elif alg1 == "nn":
            self.agent1_params.update(
                {
                    "weight_file": self.nn1_weight_var.get(),
                    "epsilon": float(self.nn1_epsilon_var.get()),
                    "learning_rate": float(self.nn1_lr_var.get()),
                    "gamma": float(self.nn1_gamma_var.get()),
                    "win_reward": float(self.nn1_win_var.get()),
                    "loss_penalty": float(self.nn1_loss_var.get()),
                    "draw_reward": float(self.nn1_draw_var.get()),
                }
            )

        if alg2 == "minimax":
            self.agent2_params["depth"] = max(1, self.depth2_var.get())
        elif alg2 == "montecarlo":
            self.agent2_params["n_playouts"] = max(1, self.playouts2_var.get())
        elif alg2 == "rl":
            self.agent2_params.update(
                {
                    "weight_file": self.rl2_weight_var.get(),
                    "epsilon": float(self.rl2_epsilon_var.get()),
                    "alpha": float(self.rl2_alpha_var.get()),
                    "win_reward": float(self.rl2_win_var.get()),
                    "loss_penalty": float(self.rl2_loss_var.get()),
                    "draw_reward": float(self.rl2_draw_var.get()),
                }
            )
        elif alg2 == "nn":
            self.agent2_params.update(
                {
                    "weight_file": self.nn2_weight_var.get(),
                    "epsilon": float(self.nn2_epsilon_var.get()),
                    "learning_rate": float(self.nn2_lr_var.get()),
                    "gamma": float(self.nn2_gamma_var.get()),
                    "win_reward": float(self.nn2_win_var.get()),
                    "loss_penalty": float(self.nn2_loss_var.get()),
                    "draw_reward": float(self.nn2_draw_var.get()),
                }
            )

        games = max(1, self.games_var.get())
        if self.human_side is not None:
            games = 1
        self.num_games = games

        # Reset results
        self.wins1 = self.wins2 = self.draws = 0
        self.current_game = 0

        self.agent1_func: Callable[..., int] = AGENT_MAP[alg1]
        self.agent2_func: Callable[..., int] = AGENT_MAP[alg2]
        self.show_board = self.show_board_var.get()

        self.text.delete("1.0", tk.END)
        self.log(
            f"Starting tournament: Bot 1 = {alg1}, Bot 2 = {alg2}, games = {self.num_games}"
        )

        if self.human_side == "both":
            self.log("Two-player human game. Click to alternate turns.")
        elif self.human_side is not None:
            self.log("Human vs AI game. Click on a column to make your move.")

        self.reset_board()
        self.running = True
        self.master.after(100, self._start_next_game)

    def _start_next_game(self) -> None:
        if not self.running:
            return
        if self.current_game >= self.num_games:
            self._finish_tournament()
            return

        strategy = self.start_strategy_var.get()
        i = self.current_game
        if strategy == "random":
            self.bot1_starts = bool(random.getrandbits(1))
        elif strategy == "fixed_bot1":
            self.bot1_starts = True
        elif strategy == "fixed_bot2":
            self.bot1_starts = False
        elif strategy == "every_n":
            n = max(1, self.every_n_var.get())
            group = i // n
            self.bot1_starts = group % 2 == 0
        else:  # alternate
            self.bot1_starts = i % 2 == 0

        self.current_turn = 0 if self.bot1_starts else 1
        self.reset_board()

        # Per-game RL move containers
        self.moves1 = []
        self.moves2 = []
        if self.bot1_name == "rl":
            self.agent1_params["record_moves"] = self.moves1
        else:
            self.agent1_params.pop("record_moves", None)
        if self.bot2_name == "rl":
            self.agent2_params["record_moves"] = self.moves2
        else:
            self.agent2_params.pop("record_moves", None)

        # Per-game NN move containers
        self.nn_moves1 = []
        self.nn_moves2 = []
        if self.bot1_name == "nn":
            self.agent1_params["record_moves"] = self.nn_moves1
        if self.bot2_name == "nn":
            self.agent2_params["record_moves"] = self.nn_moves2

        if self.human_side == "both":
            starter = "Player 1 (red)" if self.current_turn == 0 else "Player 2 (yellow)"
            self.log(f"Game {self.current_game + 1}: {starter} starts.")
            # No AI call here; both sides will click manually
        elif self.human_side is not None:
            if self.human_side == 0:
                self.log(f"Game {self.current_game + 1}: You are Bot 1 (red).")
            else:
                self.log(f"Game {self.current_game + 1}: You are Bot 2 (yellow).")
            if self.current_turn != self.human_side:
                self.master.after(100, self._ai_move_human_game)
        else:
            starter = "Bot 1" if self.bot1_starts else "Bot 2"
            self.log(f"Game {self.current_game + 1}: {starter} starts.")
            self.master.after(100, self._play_ai_vs_ai)

    def _finish_tournament(self) -> None:
        if not (self.current_game or self.wins1 or self.wins2 or self.draws):
            return
        self.running = False
        played = self.current_game if self.current_game else self.num_games
        summary = (
            f"\n=== Final Score ===\n"
            f"Bot 1 ({self.bot1_name}): {self.wins1} wins\n"
            f"Bot 2 ({self.bot2_name}): {self.wins2} wins\n"
            f"Draws: {self.draws}\n"
            f"Total games: {played}\n"
        )
        self.log(summary)
        messagebox.showinfo("Tournament finished", summary)

    # ------------------------------------------------------------------
    # AI vs AI loop
    # ------------------------------------------------------------------
    def _play_ai_vs_ai(self) -> None:
        if not self.running:
            return

        valid_cols = get_valid_locations(self.board)
        if not valid_cols:
            # draw
            self.log(f"Game {self.current_game + 1}: Draw")
            self._update_rl_after_game("draw")
            self.draws += 1
            self.current_game += 1

            # If we are showing the board, keep a small pause.
            # Otherwise, jump immediately to next game.
            delay_end = 300 if self.show_board else 0
            self.master.after(delay_end, self._start_next_game)
            return

        if self.current_turn == 0:
            piece = AI_PIECE
            agent = self.agent1_func
            params = self.agent1_params
        else:
            piece = PLAYER_PIECE
            agent = self.agent2_func
            params = self.agent2_params
    
        col = agent(self.board, piece, **params)
        if col not in valid_cols:
            col = random.choice(valid_cols)
        row = get_next_open_row(self.board, col)
        drop_piece(self.board, row, col, piece)
    
        if self.show_board:
            self.draw_board()

        line = winning_move(self.board, piece)
        if line:
            # Only highlight if we are actually showing the board animation
            if self.show_board:
                self._highlight_winning_line(line)

            winner = "Bot 1" if self.current_turn == 0 else "Bot 2"
            self.log(f"Game {self.current_game + 1}: {winner} wins.")
            if self.current_turn == 0:
                self.wins1 += 1
                self._update_rl_after_game("agent1")
            else:
                self.wins2 += 1
                self._update_rl_after_game("agent2")
            self.current_game += 1

            # Pause only in visual mode
            delay_end = 900 if self.show_board else 0
            self.master.after(delay_end, self._start_next_game)
            return

        # Continue same game
        self.current_turn = 1 - self.current_turn
        delay_move = 200 if self.show_board else 0
        self.master.after(delay_move, self._play_ai_vs_ai)


    # ------------------------------------------------------------------
    # Human / Human vs AI
    # ------------------------------------------------------------------
    def _handle_click(self, event) -> None:
        if not self.running or self.human_side is None:
            return

        col = int(event.x // self.CELL_SIZE)
        if col < 0 or col >= COLUMNS:
            return

        # Two-human mode: allow whichever turn is current_turn
        if self.human_side == "both":
            pass
        # Single-human mode: only allow the human's turn
        elif self.current_turn != self.human_side:
            return

        valid_cols = get_valid_locations(self.board)
        if col not in valid_cols:
            return

        # Decide piece depending on mode and whose turn it is
        if self.human_side == "both":
            # Player 1 = Bot1 colour (red), Player 2 = Bot2 colour (yellow)
            piece = AI_PIECE if self.current_turn == 0 else PLAYER_PIECE
        else:
            # Single human is always associated with AI_PIECE if side 0 else PLAYER_PIECE if side 1
            piece = AI_PIECE if self.human_side == 0 else PLAYER_PIECE

        row = get_next_open_row(self.board, col)
        drop_piece(self.board, row, col, piece)
        self.draw_board()

        line = winning_move(self.board, piece)
        if line:
            self._highlight_winning_line(line)

            # Two-human mode: no RL, just track winner
            if self.human_side == "both":
                winner = "Player 1 (red)" if self.current_turn == 0 else "Player 2 (yellow)"
                self.log(f"Game {self.current_game + 1}: {winner} wins!")
                if self.current_turn == 0:
                    self.wins1 += 1
                else:
                    self.wins2 += 1
                self.current_game += 1
                self._finish_tournament()
                return

            # Single human vs AI mode:
            self.log(f"Game {self.current_game + 1}: You win!")
            if self.human_side == 0:
                self._update_rl_after_game("agent2_lost")
                self.wins1 += 1
            else:
                self._update_rl_after_game("agent1_lost")
                self.wins2 += 1
            self.current_game += 1
            self._finish_tournament()
            return

        if not get_valid_locations(self.board):
            self.log(f"Game {self.current_game + 1}: Draw")
            self._update_rl_after_game("draw")
            self.draws += 1
            self.current_game += 1
            self._finish_tournament()
            return

        # Next turn
        self.current_turn = 1 - self.current_turn

        # In two-human mode we just alternate and wait for next click.
        if self.human_side == "both":
            return

        # In single-human mode: schedule AI if it's now AI's turn
        self.master.after(200, self._ai_move_human_game)

    def _ai_move_human_game(self) -> None:
        if not self.running or self.human_side is None:
            return
        if self.human_side == "both":
            # Safety: should never be called in two-human mode
            return

        valid_cols = get_valid_locations(self.board)
        if not valid_cols:
            self.log(f"Game {self.current_game + 1}: Draw")
            self._update_rl_after_game("draw")
            self.draws += 1
            self.current_game += 1
            self._finish_tournament()
            return

        # If human_side == 0: human is Bot1, AI is Bot2
        # If human_side == 1: human is Bot2, AI is Bot1
        if self.human_side == 0:
            piece = PLAYER_PIECE
            agent = self.agent2_func
            params = self.agent2_params
        else:
            piece = AI_PIECE
            agent = self.agent1_func
            params = self.agent1_params

        col = agent(self.board, piece, **params)
        if col not in valid_cols:
            col = random.choice(valid_cols)
        row = get_next_open_row(self.board, col)
        drop_piece(self.board, row, col, piece)
        self.draw_board()

        line = winning_move(self.board, piece)
        if line:
            self._highlight_winning_line(line)
            winner = "Bot 2" if self.human_side == 0 else "Bot 1"
            self.log(f"Game {self.current_game + 1}: {winner} wins.")
            if self.human_side == 0:
                self.wins2 += 1
                self._update_rl_after_game("agent2")
            else:
                self.wins1 += 1
                self._update_rl_after_game("agent1")
            self.current_game += 1
            self._finish_tournament()
            return

        if not get_valid_locations(self.board):
            self.log(f"Game {self.current_game + 1}: Draw")
            self._update_rl_after_game("draw")
            self.draws += 1
            self.current_game += 1
            self._finish_tournament()
            return

        # Back to human
        self.current_turn = self.human_side

    # ------------------------------------------------------------------
    # RL and NN update helper
    # ------------------------------------------------------------------
    def _update_rl_after_game(self, outcome: str) -> None:
        # Agent1 RL
        if self.bot1_name == "rl":
            if outcome in ("agent1",):
                res = "win"
            elif outcome in ("agent1_lost", "agent2"):
                res = "loss"
            elif outcome == "draw":
                res = "draw"
            else:
                res = None
            if res is not None:
                p = self.agent1_params
                update_rl_weights(
                    p["weight_file"],
                    self.moves1,
                    res,
                    alpha=p.get("alpha", 0.1),
                    win_reward=p.get("win_reward", 1.0),
                    loss_penalty=p.get("loss_penalty", -1.0),
                    draw_reward=p.get("draw_reward", 0.0),
                )

        # Agent2 RL
        if self.bot2_name == "rl":
            if outcome in ("agent2",):
                res = "win"
            elif outcome in ("agent2_lost", "agent1"):
                res = "loss"
            elif outcome == "draw":
                res = "draw"
            else:
                res = None
            if res is not None:
                p = self.agent2_params
                update_rl_weights(
                    p["weight_file"],
                    self.moves2,
                    res,
                    alpha=p.get("alpha", 0.1),
                    win_reward=p.get("win_reward", 1.0),
                    loss_penalty=p.get("loss_penalty", -1.0),
                    draw_reward=p.get("draw_reward", 0.0),
                )

        # Agent1 NN
        if self.bot1_name == "nn":
            if outcome in ("agent1",):
                res = "win"
            elif outcome in ("agent1_lost", "agent2"):
                res = "loss"
            elif outcome == "draw":
                res = "draw"
            else:
                res = None
            if res is not None:
                p = self.agent1_params
                update_nn_weights(
                    p["weight_file"],
                    self.nn_moves1,
                    res,
                    learning_rate=p.get("learning_rate", 0.001),
                    gamma=p.get("gamma", 0.95),
                    win_reward=p.get("win_reward", 1.0),
                    loss_penalty=p.get("loss_penalty", -1.0),
                    draw_reward=p.get("draw_reward", 0.0),
                )

        # Agent2 NN
        if self.bot2_name == "nn":
            if outcome in ("agent2",):
                res = "win"
            elif outcome in ("agent2_lost", "agent1"):
                res = "loss"
            elif outcome == "draw":
                res = "draw"
            else:
                res = None
            if res is not None:
                p = self.agent2_params
                update_nn_weights(
                    p["weight_file"],
                    self.nn_moves2,
                    res,
                    learning_rate=p.get("learning_rate", 0.001),
                    gamma=p.get("gamma", 0.95),
                    win_reward=p.get("win_reward", 1.0),
                    loss_penalty=p.get("loss_penalty", -1.0),
                    draw_reward=p.get("draw_reward", 0.0),
                )


def main() -> None:
    root = tk.Tk()
    app = TournamentGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
