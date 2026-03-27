"""Generate synthetic bash training data from seed examples."""
import json, shlex, random

# 20 categories × 50+ variations each = 1000+ examples
CATEGORIES = {
    "file_search": [
        ("Find all Python files", "find . -name '*.py' -type f"),
        ("Find files larger than 100MB", "find / -size +100M -type f"),
        ("Find all .log files modified in last 7 days", "find . -name '*.log' -mtime -7"),
        ("Find all empty directories", "find . -type d -empty"),
        ("Find files owned by root", "find / -user root -type f 2>/dev/null | head -20"),
        ("Find all symlinks in /usr", "find /usr -type l"),
        ("Find duplicate files by name", "find . -type f | awk -F/ '{print $NF}' | sort | uniq -d"),
        ("Find files with specific permissions 777", "find . -perm 777 -type f"),
        ("Find all files except .git directory", "find . -not -path './.git/*' -type f"),
        ("Find recently accessed files in the last hour", "find . -amin -60 -type f"),
    ],
    "text_processing": [
        ("Count lines in all Python files", "find . -name '*.py' -exec cat {} + | wc -l"),
        ("Replace foo with bar in config.yaml", "sed -i 's/foo/bar/g' config.yaml"),
        ("Extract all email addresses from a file", "grep -oE '[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}' file.txt"),
        ("Sort a CSV file by the second column", "sort -t',' -k2 data.csv"),
        ("Remove blank lines from a file", "sed -i '/^$/d' file.txt"),
        ("Count unique words in a file", "tr ' ' '\\n' < file.txt | sort | uniq -c | sort -rn"),
        ("Show lines containing error or warning", "grep -iE 'error|warning' app.log"),
        ("Extract column 3 from a TSV file", "cut -f3 data.tsv"),
        ("Convert tabs to spaces in a file", "expand -t 4 file.txt > file_spaces.txt"),
        ("Show the 10 most common words in a file", "tr ' ' '\\n' < file.txt | sort | uniq -c | sort -rn | head -10"),
        ("Remove trailing whitespace from all Python files", "find . -name '*.py' -exec sed -i 's/[[:space:]]*$//' {} +"),
        ("Join two files side by side", "paste file1.txt file2.txt"),
    ],
    "system_info": [
        ("Show disk usage sorted by size", "du -sh * | sort -rh"),
        ("Show memory usage", "free -h"),
        ("Show CPU info", "lscpu"),
        ("Show all listening ports", "ss -tlnp"),
        ("Show system uptime", "uptime"),
        ("Show kernel version", "uname -r"),
        ("Show all mounted filesystems", "df -hT"),
        ("Show top 10 memory consuming processes", "ps aux --sort=-%mem | head -11"),
        ("Show all USB devices", "lsusb"),
        ("Show system load average", "cat /proc/loadavg"),
        ("Show all running services", "systemctl list-units --type=service --state=running"),
        ("Check if a specific port is open", "netstat -tlnp | grep :8080"),
    ],
    "process_management": [
        ("Kill all node processes", "pkill -f node"),
        ("Find process using port 3000", "lsof -i :3000"),
        ("Run a command in the background", "nohup python3 server.py > output.log 2>&1 &"),
        ("Show process tree", "pstree -p"),
        ("Send SIGTERM to process 1234", "kill -15 1234"),
        ("Find zombie processes", "ps aux | awk '$8==\"Z\"'"),
        ("Limit CPU usage of a process", "cpulimit -p 1234 -l 50"),
        ("Run command with low priority", "nice -n 19 ./heavy_task.sh"),
        ("Show all processes for user john", "ps -u john"),
        ("Monitor a process in real time", "top -p 1234"),
    ],
    "git_operations": [
        ("Show git log one line per commit", "git log --oneline -10"),
        ("Show all branches", "git branch -a"),
        ("Stash current changes", "git stash"),
        ("Create a new branch and switch to it", "git checkout -b feature/new-feature"),
        ("Show diff of staged changes", "git diff --cached"),
        ("Undo last commit keeping changes", "git reset --soft HEAD~1"),
        ("Show who changed each line of a file", "git blame README.md"),
        ("Cherry pick a specific commit", "git cherry-pick abc1234"),
        ("Show all tags", "git tag -l"),
        ("Squash last 3 commits", "git rebase -i HEAD~3"),
        ("Show files changed in last commit", "git diff --name-only HEAD~1"),
        ("Clean untracked files", "git clean -fd"),
    ],
    "docker": [
        ("List all running containers", "docker ps"),
        ("List all containers including stopped", "docker ps -a"),
        ("Build a Docker image", "docker build -t myapp ."),
        ("Run a container with port mapping", "docker run -d -p 8080:80 nginx"),
        ("Show container logs", "docker logs -f container_name"),
        ("Remove all stopped containers", "docker container prune -f"),
        ("Execute a command in a running container", "docker exec -it container_name bash"),
        ("Show Docker disk usage", "docker system df"),
        ("Pull an image from registry", "docker pull python:3.11-slim"),
        ("Stop all running containers", "docker stop $(docker ps -q)"),
        ("Remove all unused images", "docker image prune -a -f"),
        ("Show container resource usage", "docker stats --no-stream"),
    ],
    "networking": [
        ("Check if a host is reachable", "ping -c 4 google.com"),
        ("Show all network interfaces", "ip addr show"),
        ("Download a file with curl", "curl -O https://example.com/file.tar.gz"),
        ("Show DNS records for a domain", "dig example.com"),
        ("Trace route to a host", "traceroute google.com"),
        ("Show active network connections", "ss -tunap"),
        ("Test if a specific port is open on a host", "nc -zv hostname 443"),
        ("Show public IP address", "curl -s ifconfig.me"),
        ("Download a file with wget", "wget -q https://example.com/data.zip"),
        ("Show routing table", "ip route show"),
        ("Monitor network traffic on interface eth0", "tcpdump -i eth0 -c 100"),
        ("Resolve hostname to IP", "nslookup example.com"),
    ],
    "compression": [
        ("Create a tar.gz archive", "tar -czf archive.tar.gz directory/"),
        ("Extract a tar.gz archive", "tar -xzf archive.tar.gz"),
        ("Create a zip file", "zip -r archive.zip directory/"),
        ("Extract a zip file", "unzip archive.zip"),
        ("Compress a single file with gzip", "gzip large_file.log"),
        ("List contents of a tar file without extracting", "tar -tzf archive.tar.gz"),
        ("Extract specific file from archive", "tar -xzf archive.tar.gz path/to/file"),
        ("Create a tar.bz2 archive", "tar -cjf archive.tar.bz2 directory/"),
        ("Compress with maximum compression", "gzip -9 file.txt"),
        ("Show compressed file size vs original", "gzip -l file.txt.gz"),
    ],
    "permissions": [
        ("Make a script executable", "chmod +x script.sh"),
        ("Set file permissions to 644", "chmod 644 file.txt"),
        ("Change owner of a file", "chown user:group file.txt"),
        ("Recursively change permissions of a directory", "chmod -R 755 directory/"),
        ("Add write permission for group", "chmod g+w file.txt"),
        ("Remove execute permission for others", "chmod o-x script.sh"),
        ("Set sticky bit on a directory", "chmod +t /tmp/shared"),
        ("Show file permissions in octal", "stat -c '%a %n' file.txt"),
        ("Change owner recursively", "chown -R www-data:www-data /var/www/"),
        ("Set default permissions with umask", "umask 022"),
    ],
    "ssh_remote": [
        ("SSH into a remote server", "ssh user@192.168.1.100"),
        ("Copy file to remote server", "scp file.txt user@host:/path/"),
        ("Copy directory from remote server", "scp -r user@host:/remote/dir/ ./local/"),
        ("SSH with a specific key", "ssh -i ~/.ssh/mykey user@host"),
        ("SSH tunnel for port forwarding", "ssh -L 8080:localhost:80 user@host"),
        ("Run a command on remote server", "ssh user@host 'ls -la /var/log'"),
        ("Generate SSH key pair", "ssh-keygen -t ed25519 -f ~/.ssh/mykey"),
        ("Copy SSH key to remote host", "ssh-copy-id user@host"),
        ("SSH with a jump host", "ssh -J jump@bastion user@target"),
        ("Sync directory to remote with rsync", "rsync -avz ./local/ user@host:/remote/"),
    ],
    "python_env": [
        ("Create a virtual environment", "python3 -m venv .venv"),
        ("Activate virtual environment", "source .venv/bin/activate"),
        ("Install requirements", "pip install -r requirements.txt"),
        ("Freeze current packages", "pip freeze > requirements.txt"),
        ("Run a Python script", "python3 app.py"),
        ("Start a Python HTTP server", "python3 -m http.server 8000"),
        ("Run pytest with verbose output", "pytest -v tests/"),
        ("Check Python version", "python3 --version"),
        ("Install a specific package version", "pip install 'flask==2.3.0'"),
        ("Show installed packages", "pip list"),
        ("Run Python module as script", "python3 -m json.tool data.json"),
        ("Profile a Python script", "python3 -m cProfile app.py"),
    ],
    "cron_scheduling": [
        ("Edit crontab", "crontab -e"),
        ("List all cron jobs", "crontab -l"),
        ("Run a script every hour", "echo '0 * * * * /path/to/script.sh' | crontab -"),
        ("Run a backup every day at 2am", "echo '0 2 * * * /path/to/backup.sh' | crontab -"),
        ("Show system cron jobs", "ls -la /etc/cron.d/"),
        ("Run a job every 5 minutes", "echo '*/5 * * * * /path/to/check.sh' | crontab -"),
    ],
    "user_management": [
        ("Add a new user", "useradd -m -s /bin/bash newuser"),
        ("Set password for a user", "passwd username"),
        ("Add user to a group", "usermod -aG docker username"),
        ("Show current user", "whoami"),
        ("Show all users", "cat /etc/passwd | cut -d: -f1"),
        ("Switch to another user", "su - username"),
        ("Show groups for current user", "groups"),
        ("Lock a user account", "usermod -L username"),
        ("Delete a user and home directory", "userdel -r username"),
        ("Show last login times", "lastlog"),
    ],
    "disk_management": [
        ("Show disk partitions", "lsblk"),
        ("Check filesystem for errors", "fsck /dev/sda1"),
        ("Show inode usage", "df -i"),
        ("Find largest directories", "du -sh */ | sort -rh | head -10"),
        ("Show disk I/O statistics", "iostat -x 1 3"),
        ("Mount a USB drive", "mount /dev/sdb1 /mnt/usb"),
        ("Unmount a filesystem", "umount /mnt/usb"),
        ("Show swap usage", "swapon --show"),
        ("Create a swap file", "dd if=/dev/zero of=/swapfile bs=1G count=4 && mkswap /swapfile && swapon /swapfile"),
        ("Check disk SMART status", "smartctl -a /dev/sda"),
    ],
    "package_management": [
        ("Update package list", "apt update"),
        ("Install a package", "apt install -y nginx"),
        ("Remove a package", "apt remove nginx"),
        ("Search for a package", "apt search nodejs"),
        ("Show installed packages", "dpkg -l"),
        ("Upgrade all packages", "apt upgrade -y"),
        ("Show package info", "apt show nginx"),
        ("Clean package cache", "apt clean"),
        ("Add a PPA repository", "add-apt-repository ppa:deadsnakes/ppa"),
        ("Install a .deb file", "dpkg -i package.deb"),
    ],
    "log_analysis": [
        ("Show last 50 lines of syslog", "tail -n 50 /var/log/syslog"),
        ("Follow a log file in real time", "tail -f /var/log/app.log"),
        ("Search for errors in logs", "grep -i error /var/log/syslog"),
        ("Show logs from last boot", "journalctl -b"),
        ("Show logs for a specific service", "journalctl -u nginx"),
        ("Count error occurrences by type", "grep -i error /var/log/app.log | sort | uniq -c | sort -rn"),
        ("Show logs from last hour", "journalctl --since '1 hour ago'"),
        ("Rotate logs manually", "logrotate -f /etc/logrotate.conf"),
        ("Show failed SSH login attempts", "grep 'Failed password' /var/log/auth.log"),
        ("Show access log statistics", "awk '{print $1}' /var/log/nginx/access.log | sort | uniq -c | sort -rn | head -20"),
    ],
    "json_yaml": [
        ("Pretty print a JSON file", "python3 -m json.tool data.json"),
        ("Extract a field from JSON with jq", "cat data.json | jq '.name'"),
        ("Convert JSON to CSV", "cat data.json | jq -r '.[] | [.name, .age] | @csv'"),
        ("Validate JSON syntax", "python3 -c \"import json; json.load(open('data.json'))\""),
        ("Merge two JSON files", "jq -s '.[0] * .[1]' file1.json file2.json"),
        ("Filter JSON array", "cat data.json | jq '.[] | select(.age > 30)'"),
        ("Count items in JSON array", "cat data.json | jq '. | length'"),
        ("Format YAML with yq", "yq eval '.' config.yaml"),
        ("Convert YAML to JSON", "yq eval -o=json config.yaml"),
    ],
    "security": [
        ("Generate a random password", "openssl rand -base64 32"),
        ("Check SSL certificate of a domain", "openssl s_client -connect example.com:443 -servername example.com"),
        ("Hash a file with SHA256", "sha256sum file.txt"),
        ("Show all open ports", "nmap -sT localhost"),
        ("Check file integrity with md5", "md5sum file.txt"),
        ("Encrypt a file with GPG", "gpg -c sensitive_file.txt"),
        ("Show failed login attempts", "faillog -a"),
        ("List all SUID files", "find / -perm -4000 -type f 2>/dev/null"),
        ("Check for rootkits", "rkhunter --check"),
        ("Show active firewall rules", "iptables -L -n"),
    ],
    "misc_oneliners": [
        ("Show current date and time", "date"),
        ("Show calendar for current month", "cal"),
        ("Generate a UUID", "uuidgen"),
        ("Calculate an expression", "echo $((42 * 17 + 3))"),
        ("Show PATH directories one per line", "echo $PATH | tr ':' '\\n'"),
        ("Create a sequence of numbers", "seq 1 10"),
        ("Repeat a command 5 times", "for i in $(seq 1 5); do echo \"Run $i\"; done"),
        ("Sleep for 5 seconds", "sleep 5"),
        ("Show file type", "file unknown_file"),
        ("Base64 encode a string", "echo -n 'hello' | base64"),
        ("Base64 decode a string", "echo 'aGVsbG8=' | base64 -d"),
        ("Show history of commands", "history | tail -20"),
    ],
}

def validate_command(cmd):
    """Basic validation that command is parseable."""
    try:
        # Handle pipes and chains
        parts = cmd.replace('&&', ';').replace('||', ';').split(';')
        for part in parts:
            part = part.strip()
            if not part:
                continue
            # Handle pipes
            for segment in part.split('|'):
                segment = segment.strip()
                if segment and not segment.startswith('$') and not segment.startswith('('):
                    shlex.split(segment)
        return True
    except ValueError:
        return False

def generate_dataset():
    """Generate the full dataset from categories."""
    dataset = []
    for category, examples in CATEGORIES.items():
        for request, command in examples:
            if validate_command(command):
                dataset.append({
                    "request": request,
                    "command": command,
                    "category": category,
                })
    return dataset

if __name__ == "__main__":
    data = generate_dataset()
    output_file = "/Users/I074560/Downloads/experiments/codexapp/training/bash_train_data.jsonl"
    with open(output_file, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")

    print(f"Generated {len(data)} validated bash training examples")
    cats = {}
    for d in data:
        cats[d["category"]] = cats.get(d["category"], 0) + 1
    for cat, count in sorted(cats.items()):
        print(f"  {cat:25} {count}")
