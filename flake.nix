{
  description = "kv-gap: Lean 4 proofs and measurements for KV-cache compression";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];

      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f (import nixpkgs { inherit system; }));

      pythonFor = pkgs: pkgs.python3.withPackages (ps: [ ps.numpy ]);

      basePackages = pkgs: [
        pkgs.elan
        pkgs.uv
        pkgs.git
        pkgs.gnumake
        pkgs.gcc
        pkgs.pkg-config
        pkgs.openssl
        pkgs.zlib
        pkgs.curl
        pkgs.cacert
        (pythonFor pkgs)
        pkgs.bashInteractive
        pkgs.coreutils
        pkgs.findutils
        pkgs.gnugrep
        pkgs.gnused
        pkgs.which
      ];

      shellHook = pkgs: ''
        export SSL_CERT_FILE="${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt"
        export LEAN_NUM_THREADS="''${LEAN_NUM_THREADS:-$(nproc)}"

        # NixOS: CUDA wheels need the host driver's libcuda.so.1 on the loader path.
        nvidia_smi=""
        if [ -x /run/current-system/sw/bin/nvidia-smi ]; then
          nvidia_smi=/run/current-system/sw/bin/nvidia-smi
        elif command -v nvidia-smi >/dev/null 2>&1; then
          nvidia_smi=nvidia-smi
        fi
        if [ -n "$nvidia_smi" ]; then
          driver="$($nvidia_smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d '[:space:]')" || true
          if [ -n "$driver" ]; then
            for d in /nix/store/*nvidia-x11-"$driver"/lib; do
              if [ -e "$d/libcuda.so.1" ]; then
                export LD_LIBRARY_PATH="$d:''${LD_LIBRARY_PATH:-}"
                break
              fi
            done
          fi
        fi

        echo "kv-gap dev shell (jobs=$(nproc))"
        echo "  verify:  nix run .#verify   (Lean build + audit + Python checks)"
        echo "  bench:   nix run .#bench"
        echo "  replay:  nix run .#replay -- --input experiments/results/attention/gpt2_512/gpt2 --workers $(nproc)"
        echo "  paper:   nix run .#paper"
        echo "  demo:    nix run .#demo"
      '';

      verify =
        pkgs:
        pkgs.writeShellApplication {
          name = "kv-gap-verify";
          runtimeInputs = basePackages pkgs;
          text = ''
            set -euo pipefail
            cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
            export LEAN_NUM_THREADS="''${LEAN_NUM_THREADS:-$(nproc)}"

            if [ ! -d .lake/packages/mathlib ]; then
              lake exe cache get
            fi
            lake build
            lake env lean checks/AuditAxioms.lean

            for f in checks/check_*.py; do
              echo "== $f"
              python3 "$f"
            done
          '';
        };

      bench =
        pkgs:
        pkgs.writeShellApplication {
          name = "kv-gap-bench";
          runtimeInputs = [
            (pythonFor pkgs)
            pkgs.coreutils
            pkgs.bash
          ];
          text = ''
            set -euo pipefail
            cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
            python3 experiments/bench_certified_kv.py
          '';
        };

      replay =
        pkgs:
        pkgs.writeShellApplication {
          name = "kv-gap-replay";
          runtimeInputs = [
            (pythonFor pkgs)
            pkgs.coreutils
            pkgs.findutils
            pkgs.gnugrep
            pkgs.bash
          ];
          text = ''
            set -euo pipefail
            cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"

            py=".venv/bin/python"
            if [ ! -x "$py" ]; then
              py="python3"
            fi

            args=("$@")
            has_workers=0
            device="cpu"
            for ((i = 0; i < ''${#args[@]}; i++)); do
              if [ "''${args[$i]}" = "--workers" ]; then
                has_workers=1
              fi
              if [ "''${args[$i]}" = "--device" ] && [ $((i + 1)) -lt ''${#args[@]} ]; then
                device="''${args[$((i + 1))]}"
              fi
            done
            if [ "$has_workers" -eq 0 ] && [ "$device" = "cpu" ]; then
              args=(--workers "''${WORKERS:-$(nproc)}" "''${args[@]}")
            fi

            if [ "$device" != "cpu" ]; then
              if [ "$py" = "python3" ]; then
                echo "GPU replay needs .venv with a CUDA torch build; create it first." >&2
                exit 1
              fi
              exec experiments/gpu_env.sh "$py" experiments/replay_metrics.py "''${args[@]}"
            fi
            exec "$py" experiments/replay_metrics.py "''${args[@]}"
          '';
        };

      paper =
        pkgs:
        pkgs.writeShellApplication {
          name = "kv-gap-paper";
          runtimeInputs = [
            pkgs.tectonic
            pkgs.coreutils
            pkgs.bash
          ];
          text = ''
            set -euo pipefail
            cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
            tectonic --keep-logs paper/main.tex
          '';
        };

      demo =
        pkgs:
        pkgs.writeShellApplication {
          name = "kv-gap-demo";
          runtimeInputs = [
            (pythonFor pkgs)
            pkgs.coreutils
            pkgs.bash
          ];
          text = ''
            set -euo pipefail
            cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
            python3 -m http.server "''${PORT:-8000}" --directory demo
          '';
        };

      collect =
        pkgs:
        pkgs.writeShellApplication {
          name = "kv-gap-collect";
          runtimeInputs = [
            pkgs.bash
            pkgs.coreutils
            pkgs.findutils
            pkgs.gnugrep
            pkgs.gnused
            pkgs.git
          ];
          text = ''
            set -euo pipefail
            cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
            if [ ! -x .venv/bin/python ]; then
              echo "create .venv first:" >&2
              echo "  uv venv --python 3.12 .venv" >&2
              echo "  uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu130 torch" >&2
              echo "  uv pip install --python .venv/bin/python transformers" >&2
              exit 1
            fi
            exec experiments/gpu_env.sh .venv/bin/python experiments/collect_attention.py "$@"
          '';
        };

      pythonCheck =
        pkgs:
        pkgs.runCommand "kv-gap-python-witnesses"
          {
            nativeBuildInputs = [ (pythonFor pkgs) ];
            PYTHONDONTWRITEBYTECODE = "1";
          }
          ''
            cp -r ${self} source
            chmod -R u+w source
            cd source
            for f in checks/check_*.py; do
              echo "== $f"
              python3 "$f"
            done
            touch $out
          '';

      mkPackages =
        pkgs:
        let
          v = verify pkgs;
          b = bench pkgs;
          r = replay pkgs;
          p = paper pkgs;
          d = demo pkgs;
          c = collect pkgs;
          pc = pythonCheck pkgs;
        in
        {
          default = pc;
          verify = v;
          bench = b;
          replay = r;
          paper = p;
          demo = d;
          collect = c;
          python-witnesses = pc;
        };
    in
    {
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = (basePackages pkgs) ++ [
            pkgs.tectonic
            pkgs.nixfmt
          ];
          shellHook = shellHook pkgs;
        };
        ml = pkgs.mkShell {
          packages = [
            pkgs.uv
            pkgs.git
            pkgs.gnumake
            pkgs.gcc
            pkgs.pkg-config
            pkgs.openssl
            pkgs.zlib
            pkgs.curl
            pkgs.cacert
            (pythonFor pkgs)
            pkgs.bashInteractive
            pkgs.coreutils
          ];
          shellHook = shellHook pkgs;
        };
      });

      packages = forAllSystems mkPackages;

      apps = forAllSystems (
        pkgs:
        let
          p = mkPackages pkgs;
          app = description: program: {
            type = "app";
            inherit program;
            meta.description = description;
          };
        in
        {
          default = app "Lean build, axiom audit, and Python witness checks" "${p.verify}/bin/kv-gap-verify";
          verify = app "Lean build, axiom audit, and Python witness checks" "${p.verify}/bin/kv-gap-verify";
          bench = app "Run the synthetic certified-KV benchmark" "${p.bench}/bin/kv-gap-bench";
          replay = app "Replay eviction/merging on collected attention" "${p.replay}/bin/kv-gap-replay";
          paper = app "Build paper/main.pdf with tectonic" "${p.paper}/bin/kv-gap-paper";
          demo = app "Serve demo/index.html on localhost" "${p.demo}/bin/kv-gap-demo";
          collect = app "Collect GPT-2 attention with the local CUDA venv" "${p.collect}/bin/kv-gap-collect";
        }
      );

      checks = forAllSystems (pkgs: {
        python-witnesses = pythonCheck pkgs;
      });

      formatter = forAllSystems (
        pkgs:
        pkgs.writeShellApplication {
          name = "kv-gap-nixfmt";
          runtimeInputs = [
            pkgs.nixfmt
            pkgs.git
            pkgs.coreutils
          ];
          text = ''
            set -euo pipefail
            if [ "$#" -gt 0 ] && [ "$1" != "." ]; then
              exec nixfmt "$@"
            fi
            cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
            mapfile -t files < <(git ls-files '*.nix')
            if [ "''${#files[@]}" -gt 0 ]; then
              exec nixfmt "''${files[@]}"
            fi
          '';
        }
      );
    };
}
