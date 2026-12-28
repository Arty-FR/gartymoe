import os
import subprocess
import unittest
from unittest import mock

from gartymoe import firewall

EXE = r"F:\GartyMoE\versions\0.1.9\engine\llama-server.exe"
RULE = "v2.33|Action=Allow|Active=TRUE|Dir=In|Protocol=6|Profile=Private|LPort=8081|RA4=LocalSubnet|RA6=LocalSubnet|Name=GartyMoE|"


class Firewall(unittest.TestCase):
    def check(self, *rules, port=8081):
        return firewall.verdict(list(rules), port, EXE)

    def test_verdict(self):
        """What Windows writes in its registry, from real rules."""
        self.assertEqual(self.check(), (False, False))
        self.assertEqual(self.check(RULE), (True, False))
        self.assertEqual(self.check(RULE, port=9000), (False, False))
        self.assertEqual(self.check(RULE.replace("LPort=8081", "LPort2_10=8000-9000"), port=9000), (True, False))
        for old, new in (("TRUE", "FALSE"), ("Dir=In", "Dir=Out"), ("Protocol=6", "Protocol=17"), ("Profile=Private", "Profile=Public"), ("RA4=LocalSubnet", "RA4=192.0.2.9"), ("LPort=8081", "LPort=8082"), ("LPort=8081", "IF=x")):
            self.assertEqual(self.check(RULE.replace(old, new)), (False, False), new)
        answer = "v2.10|Action=Allow|Active=TRUE|Dir=In|Protocol=6|Profile=Private|App=" + EXE.lower() + "|Name=llama-server|Desc=llama-server|Defer=User|"
        if os.name == "nt":
            self.assertEqual(self.check(answer), (True, False))  # the answer to the question of Windows
            self.assertEqual(self.check(RULE, answer.replace("Allow", "Block")), (True, True))
        self.assertEqual(self.check(answer.replace("0.1.9", "0.1.8")), (False, False))  # another version

    def test_command(self):
        """Only the chosen port, only the local network."""
        program, arguments = firewall.command(8081, EXE, False, False)
        self.assertTrue(program.endswith("netsh.exe"))
        for part in ("dir=in", "action=allow", "protocol=TCP", "localport=8081", "profile=private", "remoteip=localsubnet"):
            self.assertIn(part, arguments.split())
        program, arguments = firewall.command(9000, EXE, True, True)
        self.assertTrue(program.endswith("cmd.exe"))
        self.assertEqual(arguments.count(" & "), 2)
        self.assertIn(f'delete rule name=all dir=in program="{EXE}"', arguments)
        self.assertLess(arguments.index('delete rule name="GartyMoE"'), arguments.index("add rule"))

    def test_asks_only_when_needed(self):
        with mock.patch.object(firewall, "WINDOWS", True), mock.patch.object(firewall, "enabled", return_value=True), mock.patch.object(firewall, "read_rules") as rules, \
                mock.patch.object(firewall, "run_as_admin") as admin:
            rules.return_value = [RULE]
            self.assertTrue(firewall.allow(8081, EXE))
            admin.assert_not_called()
            rules.return_value = []
            admin.return_value = False
            self.assertFalse(firewall.allow(8081, EXE))  # refused
            admin.side_effect = lambda *_: rules.configure_mock(return_value=[RULE]) or True
            self.assertTrue(firewall.allow(8081, EXE))

    def test_two_ports(self):
        """The server and the remote control are in one rule: opening one must not close the other."""
        both = RULE.replace("LPort=8081", "LPort=8081|LPort=47800")
        with mock.patch.object(firewall, "WINDOWS", True), mock.patch.object(firewall, "enabled", return_value=True), mock.patch.object(firewall, "read_rules", return_value=[RULE]) as rules, \
                mock.patch.object(firewall, "run_as_admin") as admin:
            admin.side_effect = lambda *_: rules.configure_mock(return_value=[both]) or True
            self.assertTrue(firewall.allow(8081, EXE, (47800, "other.exe")))
            self.assertIn("localport=8081,47800", admin.call_args[0][1])
            self.assertTrue(firewall.allow(8081, EXE, (47800, "other.exe")))
            admin.assert_called_once()

    def test_vpn(self):
        """The rule is made again when the choice changes, and only then. Addresses as Windows writes them."""
        wide = RULE.replace("RA4=LocalSubnet", "RA4=LocalSubnet|RA4=10.0.0.0/255.0.0.0|RA4=172.16.0.0/255.240.0.0|RA4=192.168.0.0/255.255.0.0|RA4=100.64.0.0/255.192.0.0")
        for rule, vpn, expected in ((RULE, True, False), (wide, True, True), (wide, False, True), (RULE.replace("|RA4", "|RA4=10.8.0.0/255.255.255.0|RA4"), True, False)):
            self.assertEqual(firewall.verdict([rule], 8081, EXE, vpn), (expected, False))
        for before, after, vpn in ((RULE, wide, True), (wide, RULE, False)):
            with mock.patch.object(firewall, "WINDOWS", True), mock.patch.object(firewall, "enabled", return_value=True), mock.patch.object(firewall, "read_rules", return_value=[before]) as rules, \
                    mock.patch.object(firewall, "run_as_admin") as admin:
                self.assertTrue(firewall.allow(8081, EXE, vpn=not vpn))
                admin.assert_not_called()
                admin.side_effect = lambda *_: rules.configure_mock(return_value=[after]) or True
                self.assertTrue(firewall.allow(8081, EXE, vpn=vpn))
                arguments = admin.call_args[0][1]
                self.assertEqual("remoteip=localsubnet,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,100.64.0.0/10" in arguments, vpn)
                self.assertIn('delete rule name="GartyMoE"', arguments)

    @unittest.skipUnless(os.name == "nt", "Windows")
    def test_real_system(self):
        """Reads this machine without changing it, and runs a compound command the way it will be run."""
        self.assertGreater(len(firewall.read_rules()), 10)
        self.assertIn(firewall.enabled(), (True, False))
        program, arguments = firewall.command(9, r"C:\no such folder\a & b.exe", True, True)
        shown = arguments.replace(f'"{program.replace("cmd.exe", "netsh.exe")}"', "echo")  # prints instead of changing the rules
        out = subprocess.run(f"{program} {shown}", capture_output=True, text=True, timeout=20).stdout.splitlines()
        self.assertEqual(len(out), 3)
        self.assertIn(r'program="C:\no such folder\a & b.exe"', out[1])


if __name__ == "__main__":
    unittest.main()
