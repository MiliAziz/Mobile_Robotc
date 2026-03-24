import subprocess

rpi_ip = "172.20.10.11"
cmd = f'ssh slam@{rpi_ip} "/home/slam/test_sequence.py"'
subprocess.run(cmd, shell=True, check=True)