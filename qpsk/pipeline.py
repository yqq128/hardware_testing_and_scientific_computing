"""在 AWGN 信道上仿真 Gray QPSK，导出 BER 数据和图表。"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import erfc

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "reports" / "qpsk"
EB_N0_DB = np.arange(13)
BIT_ENERGY = 0.5  # Es = 1，每个符号携带两个比特
AMPLITUDE = np.sqrt(BIT_ENERGY)


def map_bits(bits: np.ndarray) -> np.ndarray:
    pairs = bits.reshape(-1, 2)
    i = 1.0 - 2.0 * pairs[:, 0]
    q = 1.0 - 2.0 * pairs[:, 1]
    return AMPLITUDE * (i + 1j * q)


def decide_bits(symbols: np.ndarray) -> np.ndarray:
    return np.column_stack((symbols.real < 0, symbols.imag < 0)).astype(np.uint8).ravel()


def add_awgn(
    symbols: np.ndarray, eb_n0_db: float, rng: np.random.Generator, noise_scale: float = 1.0
) -> np.ndarray:
    # noise_scale 乘在噪声功率 N0 上：2.0 等价于信噪比下降 3 dB；1.0 与原公式逐比特一致。
    n0 = noise_scale * (BIT_ENERGY / (10 ** (eb_n0_db / 10)))
    sigma = np.sqrt(n0 / 2)
    noise_i = rng.normal(0, sigma, symbols.shape)
    noise_q = rng.normal(0, sigma, symbols.shape)
    return symbols + noise_i + 1j * noise_q


def theoretical_ber(eb_n0_db: np.ndarray) -> np.ndarray:
    return 0.5 * erfc(np.sqrt(10 ** (eb_n0_db / 10)))


def zero_error_upper_95(n_bits: int) -> float:
    """零误码时误码率的 95% 单侧上限：1 - 0.05^(1 / n_bits)。"""
    return float(-np.expm1(np.log(0.05) / n_bits))


def simulate_qpsk(
    bits: int = 400_000,
    seed: int = 2026,
    eb_n0_db: np.ndarray = EB_N0_DB,
    noise_scale: float = 1.0,
) -> pd.DataFrame:
    """无副作用的 Monte Carlo 仿真：返回与 qpsk_ber.csv 同列的 DataFrame，不读写任何文件。"""
    if bits <= 0 or bits % 2:
        raise ValueError("bits 必须是正偶数")
    if noise_scale <= 0:
        raise ValueError("noise_scale 必须大于 0")
    simulation_seed, _ = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(simulation_seed)
    sent = rng.integers(0, 2, size=bits, dtype=np.uint8)
    transmitted = map_bits(sent)
    error_counts = np.array(
        [
            np.count_nonzero(decide_bits(add_awgn(transmitted, db, rng, noise_scale)) != sent)
            for db in eb_n0_db
        ]
    )
    return pd.DataFrame(
        {
            "eb_n0_db": eb_n0_db,
            "total_bits": bits,
            "bit_errors": error_counts,
            "simulated_ber": error_counts / bits,
            "theory_ber": theoretical_ber(eb_n0_db),
            "zero_error_upper_95": np.where(error_counts == 0, zero_error_upper_95(bits), np.nan),
        }
    )


def constellation_sample(
    bits: int, seed: int, count: int = 1200
) -> tuple[np.ndarray, np.random.Generator]:
    """星座图用的发送符号与独立随机流：绘图参数不会改变 BER（与 simulate_qpsk 共用同一批比特）。"""
    simulation_seed, plot_seed = np.random.SeedSequence(seed).spawn(2)
    sent = np.random.default_rng(simulation_seed).integers(0, 2, size=bits, dtype=np.uint8)
    return map_bits(sent)[:count], np.random.default_rng(plot_seed)


def save_ber_plot(path: Path, error_counts: np.ndarray, n_bits: int, upper_95: float) -> None:
    dense_db = np.linspace(EB_N0_DB[0], EB_N0_DB[-1], 241)
    observed_errors = error_counts > 0

    figure, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.semilogy(dense_db, theoretical_ber(dense_db), color="#1e4b82", label="Theory")
    ax.semilogy(
        EB_N0_DB[observed_errors],
        error_counts[observed_errors] / n_bits,
        "o",
        color="#ad452a",
        label="Monte Carlo",
    )
    if np.any(~observed_errors):
        ax.semilogy(
            EB_N0_DB[~observed_errors],
            np.full(np.count_nonzero(~observed_errors), upper_95),
            "v",
            color="#533581",
            label="Zero errors: 95% upper bound",
        )
    ax.set(
        xlabel=r"$E_b/N_0$ (dB)",
        ylabel="Bit error rate (BER)",
        title=f"Gray-coded QPSK over AWGN · {n_bits:,} bits per point",
        xticks=EB_N0_DB,
    )
    ax.grid(True, which="major", alpha=0.35)
    ax.legend()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_constellation(
    path: Path, sample: np.ndarray, rng: np.random.Generator, noise_scale: float = 1.0
) -> None:
    ideal = map_bits(np.array([0, 0, 1, 0, 1, 1, 0, 1], dtype=np.uint8))
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.3), layout="constrained")
    for ax, db in zip(axes, (0, 8), strict=True):
        received = add_awgn(sample, db, rng, noise_scale)
        ax.scatter(received.real, received.imag, s=7, alpha=0.35, label="Received")
        ax.scatter(ideal.real, ideal.imag, marker="x", s=75, color="#a12830", label="Ideal")
        ax.axhline(0, color="0.45", linewidth=0.8)
        ax.axvline(0, color="0.45", linewidth=0.8)
        ax.set(
            title=rf"$E_b/N_0$ = {db} dB",
            xlabel="In-phase (I)",
            ylabel="Quadrature (Q)",
            xlim=(-2.5, 2.5),
            ylim=(-2.5, 2.5),
            aspect="equal",
        )
        ax.legend(loc="upper right")
    figure.suptitle("QPSK received constellation")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QPSK 复基带链路仿真与 BER 曲线")
    parser.add_argument(
        "--bits", type=int, default=400_000, help="每个信噪比的比特数（默认 400000）"
    )
    parser.add_argument("--seed", type=int, default=2026, help="随机种子（默认 2026）")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="产物目录")
    args = parser.parse_args(argv)
    if args.bits <= 0 or args.bits % 2:
        parser.error("--bits 必须是正偶数")
    if args.seed < 0:
        parser.error("--seed 必须是非负整数")

    table = simulate_qpsk(args.bits, args.seed)
    sample, plot_rng = constellation_sample(args.bits, args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # 行尾保持 CRLF（原来用 csv.writer 写出），让重构前后的 CSV 逐字节一致。
    table.to_csv(args.output_dir / "qpsk_ber.csv", index=False, lineterminator="\r\n")

    plt.switch_backend("Agg")
    plt.rcParams.update({"font.size": 11})
    save_ber_plot(
        args.output_dir / "qpsk_ber.png",
        table["bit_errors"].to_numpy(),
        args.bits,
        zero_error_upper_95(args.bits),
    )
    save_constellation(args.output_dir / "qpsk_constellation.png", sample, plot_rng)
    print(
        f"每点 {args.bits:,} 比特，随机种子 {args.seed}。已写入 BER 表和两张图：{args.output_dir.resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
