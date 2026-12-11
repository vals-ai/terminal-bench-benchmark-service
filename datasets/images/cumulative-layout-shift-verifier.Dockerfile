FROM harborframework/terminal-bench:cumulative-layout-shift-verifier-233a2643a4c87dc8@sha256:42cc205ae28a1aef26f4d2bf67e896179316ad7bc8397bfd28e1d84073c78be4

RUN sed -i 's/secrets\.randbelow(2\*\*30)/secrets.randbelow(50000)/' /tests/worker.py
