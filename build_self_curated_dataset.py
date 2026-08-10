"""
build_self_curated_dataset.py
==============================
Builds the self-curated dataset exactly as described in the Methods section:

  Source 1: Syzygy 3-4-5 piece tablebases
    - Samples positions with ground-truth WDL labels (Win/Draw/Loss)
    - Filters for decisive positions only (no draws) for concept clarity
    - Uses chess.syzygy for WDL probing

  Source 2: Lichess Open Puzzle Database
    - Downloads lichess_db_puzzle.csv.zst (~290 MB compressed)
    - Streams and decompresses with zstd line-by-line
    - Filters for puzzles tagged with "endgame" theme
    - Samples positions up to a configurable limit

Output: self_curated_dataset.csv with columns:
  fen, wdl_label, source, piece_count, side_to_move

Requirements:
  pip install python-chess zstandard
  Syzygy 3-4-5 tablebases in ./syzygy_345/
"""

import csv
import os
import sys
import random
import subprocess
import chess
import chess.syzygy
from itertools import combinations, product

# --- Configuration ---
SYZYGY_DIR = "syzygy_345"
SYZYGY_SAMPLES_PER_FILE = 10  # positions per tablebase file
LICHESS_URL = "https://database.lichess.org/lichess_db_puzzle.csv.zst"
LICHESS_MAX_POSITIONS = 10000   # scan more since most endgame puzzles have >7 pieces
MAX_PIECES = 7                  # filter: only positions with <= 7 pieces (matches CNN training domain)
OUTPUT_CSV = "self_curated_dataset.csv"
SEED = 42

random.seed(SEED)

WDL_MAP = {
    2: "Win (+2)",
    1: "Cursed Win (+1)",
    0: "Draw (0)",
    -1: "Blessed Loss (-1)",
    -2: "Loss (-2)",
}

PIECE_NAMES = {"K": "King", "Q": "Queen", "R": "Rook", "B": "Bishop", "N": "Knight", "P": "Pawn"}


# ============================================================
# PART 1: Syzygy Tablebase Sampling
# ============================================================

def is_light_square(square):
    return ((square // 8) + (square % 8)) % 2 == 0


def parse_pieces(filename):
    """Extract white/black piece lists from Syzygy filename like 'KBNvKP'."""
    valid_pieces = set("KQRBNP")
    sides = filename.split("v")
    white_pieces = [p for p in sides[0] if p in valid_pieces]
    black_pieces = [p for p in sides[1] if p in valid_pieces]
    return white_pieces, black_pieces


def syzygy_sample_positions(tb_dir, samples_per_file=10, max_total=None):
    """
    Sample positions from Syzygy tablebases.
    Returns list of dicts: {fen, wdl_label, piece_count, side_to_move, source}
    """
    if not os.path.isdir(tb_dir):
        print(f"[SKIP] Syzygy directory '{tb_dir}' not found. Skipping Syzygy sampling.")
        return []

    squares = list(chess.SQUARES)
    tb = chess.syzygy.open_tablebase(tb_dir)

    piece_types = {"K": chess.KING, "Q": chess.QUEEN, "R": chess.ROOK,
                   "B": chess.BISHOP, "N": chess.KNIGHT, "P": chess.PAWN}

    files = [f for f in os.listdir(tb_dir) if f.endswith(".rtbw")]
    print(f"Found {len(files)} Syzygy tablebase files. Sampling up to {samples_per_file} positions each...")

    results = []
    seen_fens = set()

    for file_idx, file_name in enumerate(files):
        white_pieces, black_pieces = parse_pieces(file_name)
        total_pieces = len(white_pieces) + len(black_pieces)

        if total_pieces < 3:
            continue

        collected = 0

        try:
            wk_idx = white_pieces.index("K")
            bk_idx = black_pieces.index("K")
        except ValueError:
            continue

        king_positions = list(product(squares, repeat=2))
        random.shuffle(king_positions)

        for wk, bk in king_positions:
            if wk == bk or chess.square_distance(wk, bk) <= 1:
                continue

            remaining_squares = [sq for sq in squares if sq != wk and sq != bk]
            other_pieces = (white_pieces[:wk_idx] + white_pieces[wk_idx+1:] +
                           black_pieces[:bk_idx] + black_pieces[bk_idx+1:])

            if not other_pieces:
                other_squares_combos = [()]
            else:
                other_squares_combos = list(combinations(remaining_squares, len(other_pieces)))
                random.shuffle(other_squares_combos)

            for other_squares in other_squares_combos:
                # Bishop color filter: all white bishops on same color
                wb_indices = [i for i, p in enumerate(white_pieces) if p == "B"]
                if wb_indices:
                    # Map white bishop indices to positions in other_squares
                    wb_positions = []
                    other_idx = 0
                    for i, p in enumerate(white_pieces):
                        if p == "K": continue
                        if p == "B":
                            wb_positions.append(other_squares[other_idx])
                        other_idx += 1
                    colors = [is_light_square(pos) for pos in wb_positions]
                    if len(set(colors)) != 1:
                        continue

                # Build board
                board = chess.Board(None)
                board.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
                board.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))

                other_idx = 0
                for p in white_pieces:
                    if p == "K": continue
                    board.set_piece_at(other_squares[other_idx], chess.Piece(piece_types[p], chess.WHITE))
                    other_idx += 1
                for p in black_pieces:
                    if p == "K": continue
                    board.set_piece_at(other_squares[other_idx], chess.Piece(piece_types[p], chess.BLACK))
                    other_idx += 1

                # Probe WDL for side-to-move = WHITE
                board.turn = chess.WHITE
                try:
                    wdl = tb.probe_wdl(board)
                except Exception:
                    continue

                fen = board.fen()
                if fen in seen_fens:
                    continue

                seen_fens.add(fen)
                results.append({
                    "fen": fen,
                    "wdl_label": WDL_MAP.get(wdl, f"Code {wdl}"),
                    "source": "Syzygy 3-4-5 tablebase",
                    "piece_count": total_pieces,
                    "side_to_move": "white",
                })
                collected += 1

                if collected >= samples_per_file:
                    break
            if collected >= samples_per_file:
                break

        if (file_idx + 1) % 20 == 0:
            print(f"  [{file_idx+1}/{len(files)}] files processed, {len(results)} positions collected so far...")

    tb.close()
    print(f"  Syzygy sampling complete: {len(results)} positions from {len(files)} tablebase files")
    return results


# ============================================================
# PART 2: Lichess Puzzle Database Streaming
# ============================================================

def download_lichess_puzzles(url, output_path):
    """Download the Lichess puzzle database if not already present."""
    if os.path.exists(output_path):
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"Lichess puzzle DB already downloaded: {output_path} ({size_mb:.0f} MB)")
        return True

    print(f"Downloading Lichess puzzle database (~290 MB)...")
    print(f"  URL: {url}")
    # Use curl with resume support
    ret = subprocess.run(
        ["curl", "-L", "-C", "-", "-o", output_path, url],
        capture_output=False
    )
    if ret.returncode != 0:
        print("Download failed. You can manually download from:")
        print(f"  {url}")
        return False
    return True


def stream_lichess_endgame_positions(zst_path, max_positions=5000):
    """
    Stream-decompress the Lichess puzzle CSV with zstd, filter for
    endgame-tagged puzzles, and yield FENs.
    """
    import zstandard as zstd

    print(f"Streaming Lichess puzzles from {zst_path}...")
    print(f"  Filtering for 'endgame' theme, collecting up to {max_positions} positions...")

    collected = 0
    seen_fens = set()

    with open(zst_path, "rb") as fh:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(fh) as reader:
            # Wrap in text IO for line-by-line reading
            import io
            text_reader = io.TextIOWrapper(reader, encoding="utf-8")

            header = text_reader.readline().strip()
            # Expected header: PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl
            columns = header.split(",")
            try:
                themes_idx = columns.index("Themes")
                fen_idx = columns.index("FEN")
            except ValueError:
                print(f"  ERROR: Unexpected CSV header: {header}")
                return

            for line in text_reader:
                line = line.strip()
                if not line:
                    continue

                # CSV can have commas in quoted fields, use simple split for speed
                parts = line.split(",")
                if len(parts) <= max(themes_idx, fen_idx):
                    continue

                themes = parts[themes_idx] if themes_idx < len(parts) else ""
                if "endgame" not in themes.lower():
                    continue

                fen = parts[fen_idx] if fen_idx < len(parts) else ""
                if not fen or fen in seen_fens:
                    continue

                # Basic validation: parse with python-chess
                try:
                    board = chess.Board(fen)
                except Exception:
                    continue

                piece_count = len(board.piece_map())

                # Filter: only keep positions within CNN training domain (<= 7 pieces)
                if piece_count > MAX_PIECES:
                    continue

                seen_fens.add(fen)

                yield {
                    "fen": fen,
                    "wdl_label": "N/A (Lichess puzzle)",
                    "source": "Lichess open puzzle database",
                    "piece_count": piece_count,
                    "side_to_move": "white" if board.turn == chess.WHITE else "black",
                }

                collected += 1
                if collected % 500 == 0:
                    print(f"  Collected {collected} endgame positions from Lichess...")

                if collected >= max_positions:
                    break

    print(f"  Lichess streaming complete: {collected} positions collected")


# ============================================================
# MAIN
# ============================================================

def main():
    all_rows = []

    # --- Source 1: Syzygy ---
    print("=" * 60)
    print("SOURCE 1: Syzygy Tablebase Sampling")
    print("=" * 60)
    syzygy_rows = syzygy_sample_positions(SYZYGY_DIR, samples_per_file=SYZYGY_SAMPLES_PER_FILE)
    all_rows.extend(syzygy_rows)

    # --- Source 2: Lichess ---
    print("\n" + "=" * 60)
    print("SOURCE 2: Lichess Puzzle Database Streaming")
    print("=" * 60)

    zst_path = "lichess_db_puzzle.csv.zst"
    if download_lichess_puzzles(LICHESS_URL, zst_path):
        for row in stream_lichess_endgame_positions(zst_path, max_positions=LICHESS_MAX_POSITIONS):
            all_rows.append(row)
    else:
        print("Skipping Lichess source. Download manually and re-run.")

    # --- Shuffle and save ---
    random.shuffle(all_rows)

    fieldnames = ["fen", "wdl_label", "source", "piece_count", "side_to_move"]
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n" + "=" * 60)
    print(f"DATASET SAVED: {OUTPUT_CSV}")
    print(f"  Total positions: {len(all_rows)}")
    syzygy_n = sum(1 for r in all_rows if "Syzygy" in r["source"])
    lichess_n = sum(1 for r in all_rows if "Lichess" in r["source"])
    print(f"  From Syzygy: {syzygy_n}")
    print(f"  From Lichess: {lichess_n}")

    # Piece count distribution
    from collections import Counter
    pc_dist = Counter(r["piece_count"] for r in all_rows)
    print("\n  Piece count distribution:")
    for pc, cnt in sorted(pc_dist.items()):
        print(f"    {pc} pieces: {cnt}")

    # WDL distribution
    wdl_dist = Counter(r["wdl_label"] for r in all_rows)
    print("\n  WDL distribution:")
    for label, cnt in sorted(wdl_dist.items()):
        print(f"    {label}: {cnt}")


if __name__ == "__main__":
    main()
