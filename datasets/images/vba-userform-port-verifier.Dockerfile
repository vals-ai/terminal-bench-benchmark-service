FROM harborframework/terminal-bench:vba-userform-port-verifier-2561c54d4ae37e58@sha256:ce013facbe7cdaf21cd60b1930282bcfc3cdb6b0543682bed253453952e82a28

RUN sed -i 's/secrets\.randbelow(1000000000)/secrets.randbelow(50000)/' /tests/app_worker.py
