{
  description = "taugap: Lean 4 proofs and measurements for KV-cache compression";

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

        echo "taugap dev shell (jobs=$(nproc))"
        echo "  verify:  nix run .#verify   (Lean build + audit + Python checks)"
        echo "  bench:   nix run .#bench"
        echo "  replay:  nix run .#replay -- --input experiments/results/attention/gpt2_512/gpt2 --workers $(nproc)"
        echo "  stop:    nix run .#stop"
        echo "  ceiling: nix run .#ceiling"
        echo "  paper:   nix run .#paper"
        echo "  demo:    nix run .#demo"
      '';

      verify =
        pkgs:
        pkgs.writeShellApplication {
          name = "taugap-verify";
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
          name = "taugap-bench";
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
          name = "taugap-replay";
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

      stop =
        pkgs:
        pkgs.writeShellApplication {
          name = "taugap-stop";
          runtimeInputs = [
            (pythonFor pkgs)
            pkgs.coreutils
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
            for ((i = 0; i < ''${#args[@]}; i++)); do
              if [ "''${args[$i]}" = "--workers" ]; then
                has_workers=1
              fi
            done
            if [ "$has_workers" -eq 0 ]; then
              args=(--workers "''${WORKERS:-$(nproc)}" "''${args[@]}")
            fi

            exec "$py" experiments/stop_attention.py "''${args[@]}"
          '';
        };

      ceiling =
        pkgs:
        pkgs.writeShellApplication {
          name = "taugap-ceiling";
          runtimeInputs = [
            (pythonFor pkgs)
            pkgs.coreutils
            pkgs.findutils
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
            device="auto"
            for ((i = 0; i < ''${#args[@]}; i++)); do
              if [ "''${args[$i]}" = "--device" ] && [ $((i + 1)) -lt ''${#args[@]} ]; then
                device="''${args[$((i + 1))]}"
              fi
            done

            if [ "$device" = "cpu" ] || [ "$py" = "python3" ]; then
              exec "$py" experiments/ceiling_slots.py "''${args[@]}"
            fi
            exec experiments/gpu_env.sh "$py" experiments/ceiling_slots.py "''${args[@]}"
          '';
        };

      paperTeX = pkgs: pkgs.texliveMedium.withPackages (ps: [
        ps.acmart
        ps.comment
        ps.enumitem
        ps.environ
        ps.framed
        ps.hyperxmp
        ps.ifmtarg
        ps.inconsolata
        ps.libertine
        ps.ncctools
        ps.newtx
        ps.pbalance
        ps.preprint
        ps.totpages
        ps.upquote
        ps.zref
      ]);

      paper =
        pkgs:
        pkgs.writeShellApplication {
          name = "taugap-paper";
          runtimeInputs = [
            (paperTeX pkgs)
            pkgs.coreutils
            pkgs.bash
            pkgs.git
          ];
          text = ''
            set -euo pipefail
            cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
            latexmk -cd -pdf -interaction=nonstopmode -halt-on-error paper/main.tex
          '';
        };

      demo =
        pkgs:
        pkgs.writeShellApplication {
          name = "taugap-demo";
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
          name = "taugap-collect";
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
            export HF_HOME="''${HF_HOME:-$HOME/.cache/huggingface}"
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
        pkgs.runCommand "taugap-python-witnesses"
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
          s = stop pkgs;
          ce = ceiling pkgs;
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
          stop = s;
          ceiling = ce;
          python-witnesses = pc;
        };
    in
    {
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = (basePackages pkgs) ++ [
            pkgs.nixfmt
            (paperTeX pkgs)
          ];
          shellHook = shellHook pkgs;
        };
        paper = pkgs.mkShell {
          packages = [ (paperTeX pkgs) ];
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
          default = app "Lean build, axiom audit, and Python witness checks" "${p.verify}/bin/taugap-verify";
          verify = app "Lean build, axiom audit, and Python witness checks" "${p.verify}/bin/taugap-verify";
          bench = app "Run the synthetic certified-KV benchmark" "${p.bench}/bin/taugap-bench";
          replay = app "Replay eviction/merging on collected attention" "${p.replay}/bin/taugap-replay";
          paper = app "Build paper/main.pdf with acmart and latexmk" "${p.paper}/bin/taugap-paper";
          demo = app "Serve demo/index.html on localhost" "${p.demo}/bin/taugap-demo";
          collect = app "Collect GPT-2 attention with the local CUDA venv" "${p.collect}/bin/taugap-collect";
          stop = app "Run P-STOP adaptive KV fetch benchmark (uses all CPU threads by default)" "${p.stop}/bin/taugap-stop";
          ceiling = app "Run P0b learned-slot empirical ceiling experiment" "${p.ceiling}/bin/taugap-ceiling";
        }
      );

      checks = forAllSystems (pkgs: {
        python-witnesses = pythonCheck pkgs;
      });

      formatter = forAllSystems (
        pkgs:
        pkgs.writeShellApplication {
          name = "taugap-nixfmt";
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
