"""PyCBC matched-filter & template-generation quickstart with ecc-surrogate.

If `PyCBC` is installed (`pip install "ecc-surrogate[pycbc]"`), `get_td_waveform` and
`get_fd_waveform` discover `eccsur_seobnr`, `eccsur_teob`, and `eccsur_teob_e040`
automatically via package entry points. Here we also demonstrate the zero-PyCBC-dependency
array interface (`generate_pycbc_td_arrays` / `generate_pycbc_fd_arrays`).
"""

from eccsur import generate_pycbc_fd_arrays, generate_pycbc_td_arrays


def main():
    # Light 35+20 Msun eccentric binary extended down to f_lower=20 Hz via 1.5PN/Peters hybrid:
    hp, hc, dt, epoch = generate_pycbc_td_arrays(
        surrogate="seobnr-v3",
        mass1=35.0,
        mass2=20.0,
        spin1z=0.2,
        spin2z=-0.1,
        eccentricity=0.10,
        mean_anomaly=1.2,
        f_lower=20.0,
        f_ref=20.0,
        distance=400.0,
        inclination=0.7,
        hybridize=True,
    )
    print(f"TD waveform: {len(hp)} samples, dt={dt*1e3:.3f} ms, epoch={epoch:.3f} s, |h+|max={abs(hp).max():.2e}")

    freqs, hp_f, hc_f, df, _ = generate_pycbc_fd_arrays(
        surrogate="seobnr-v3",
        mass1=35.0,
        mass2=20.0,
        eccentricity=0.10,
        mean_anomaly=1.2,
        f_lower=20.0,
        f_ref=20.0,
        delta_f=0.125,
    )
    print(f"FD waveform: {len(freqs)} bins, df={df} Hz, peak |h+(f)|={abs(hp_f).max():.2e}")

    try:
        from pycbc.waveform import get_fd_waveform

        hp_pycbc, _ = get_fd_waveform(
            approximant="eccsur_seobnr",
            mass1=35.0,
            mass2=20.0,
            spin1z=0.2,
            spin2z=-0.1,
            eccentricity=0.10,
            mean_anomaly=1.2,
            f_lower=20.0,
            f_ref=20.0,
            delta_f=0.125,
        )
        print("PyCBC plugin active! FrequencySeries len:", len(hp_pycbc))
    except ImportError:
        print("PyCBC not installed; install `pip install 'ecc-surrogate[pycbc]'` for get_td_waveform/get_fd_waveform.")


if __name__ == "__main__":
    main()
