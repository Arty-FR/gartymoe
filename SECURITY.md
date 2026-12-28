# Security

Please report a vulnerability with "Report a vulnerability" in the Security tab of the repository, not in a public issue. Only the latest version gets fixes.

What to know:

- The server listens on `127.0.0.1` by default. With "Local network" it listens on every network of the machine and asks for a key. The exchanges, the key included, are not encrypted: use it only on a network that you trust, and never forward its port from the internet. The key is written in the settings and in the launchers of this choice: do not share these files. To get a new key, close the application and delete `key` from `reglages.json`.
- Remote control is off by default. When it is on, GartyMoE listens on port 47800 of the local network. A PC must be paired with a code of 6 digits, valid for 5 minutes and 5 trials, which never travels on the network. Each order is then signed and can be used only once. A paired PC can read the state of the machine (model, speed, memory, numbers of the experts, address and key of the server), start one of the configurations already measured, and stop the server that GartyMoE started. It cannot send a path, an option or a command, and never receives the text of the conversations from GartyMoE. The exchanges are not encrypted: use it only on a network that you trust, and never forward this port from the internet. The keys are in `distance.json`: do not share this file. "Also allow my VPN" opens this port and the one of the server to every private address (10.x, 172.16-31.x, 192.168.x, 100.64-127.x), which only the local network and your VPN can use. To remove a PC, click "Remove" in the "Remote" tab.
- The RPC protocol of llama.cpp is neither encrypted nor authenticated. Use a remote GPU only on a trusted local network, never through the internet.
- Load models from sources you trust.
- GartyMoE sends nothing over the internet and downloads nothing. A remote GPU that you configure receives the internal values of the model over your local network, and they can reveal the text. An update is a file that you choose.
- Learning from sessions is off by default. It stores the numbers of the experts used, never the text. These numbers can still hint at the subjects of a session: treat the profiles as private and do not attach them to an issue.
