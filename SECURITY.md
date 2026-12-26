# Security

Please report a vulnerability with "Report a vulnerability" in the Security tab of the repository, not in a public issue. Only the latest version gets fixes.

What to know:

- The server listens on `127.0.0.1` by default. With "Local network" it listens on every network of the machine and asks for a key. The exchanges, the key included, are not encrypted: use it only on a network that you trust, and never forward its port from the internet. The key is written in the settings and in the launchers of this choice: do not share these files. To get a new key, close the application and delete `key` from `reglages.json`.
- The RPC protocol of llama.cpp is neither encrypted nor authenticated. Use a remote GPU only on a trusted local network, never through the internet.
- Load models from sources you trust.
- GartyMoE sends nothing over the internet and downloads nothing. A remote GPU that you configure receives the internal values of the model over your local network, and they can reveal the text. An update is a file that you choose.
- Learning from sessions is off by default. It stores the numbers of the experts used, never the text. These numbers can still hint at the subjects of a session: treat the profiles as private and do not attach them to an issue.
