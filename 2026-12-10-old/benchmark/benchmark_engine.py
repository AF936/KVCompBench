"""Compatibility entry point for the HTML-only benchmark runner."""


def main():
    from run_full_cpu_encode_gpu_decode import main as run
    run()


if __name__ == "__main__":
    main()
