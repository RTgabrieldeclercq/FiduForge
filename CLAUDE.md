# Project CLAUDE.md Template

> **Copy this file to your project root and customize it.**
> Claude Code reads this file automatically and follows its instructions.

## Project Overview

**Project Name:** [YOUR PROJECT NAME]
**Current version:** V1.0
**Description:** [One-paragraph description of what this project does]

## Repository Layout

```
project/
├── CLAUDE.md                 # THIS FILE
├── src/                      # Source code
├── CodeLog/
│   ├── Updates/CHANGELOG.md  # Version history
│   ├── Architecture/ARCHITECTURE.md
│   ├── ClaudesPlan/          # Implementation plans (one per version/feature)
│   └── References/           # Literature citations
├── Research/                 # Literature reviews
├── hpc/                      # HPC integration
├── scripts/                  # Utility scripts
├── results/                  # Output data (gitignored)
└── requirements.txt          # Python dependencies (auto-generated)
```

## Conventions

[Describe your project-specific conventions here. Examples:]
- Units: [e.g., SI, CGS, or domain-specific]
- Naming: [e.g., snake_case for functions, CamelCase for classes]
- Data formats: [e.g., NumPy .npz for arrays, JSON for configs]

## Key Technical Decisions

[Document major design choices here so Claude understands the codebase context. Examples:]
- Why a particular algorithm was chosen
- What external libraries are used and why
- Performance constraints or trade-offs

## Documentation Requirements

These are **mandatory** for every code change:

### 1. Plan First (CodeLog/ClaudesPlan/)
Before implementing any significant feature or change:
- Create `CodeLog/ClaudesPlan/V{version}_{feature_name}.md`
- Include: goal, approach, files to modify, key decisions
- This becomes the permanent record of *why* and *how*

### 2. Changelog (CodeLog/Updates/CHANGELOG.md)
Every code change must be recorded:
- New features go under `Added`
- Modifications go under `Changed`
- Bug fixes go under `Bug Fixes`
- Include parameter names, function signatures, and brief technical detail

### 3. Architecture (CodeLog/Architecture/ARCHITECTURE.md)
Update when:
- New modules or files are added
- Module responsibilities change
- Data flow between components changes
- New external dependencies are introduced

### 4. Literature Review (Research/)
Before implementing any published method:
- Create a literature review using the template in `Research/templates/`
- Document key papers, method comparison, and chosen approach
- This ensures implementation follows best practices from the field

## Version Control Workflow

1. Work on `Version-X.Y` branch
2. Every plan document = potential new version
3. When ready to release:
   - Stage and commit all changes
   - Push current branch (this IS the release)
   - Create next branch `Version-X.(Y+1)`
   - Push new branch — it becomes the working branch
4. Use `python3 scripts/version_push.py` to automate steps 3-4

Branch naming: `Version-X.Y` (e.g., `Version-1.0`, `Version-2.3`)
Version after X.9 is X.10 (or (X+1).0 for major bumps).

## Running the Code

[Add project-specific run instructions here]

```bash
# Example
python3 src/main.py --config configs/default.json
```

## Dependencies

[List key dependencies and their purpose]

- Python 3.9+
- numpy, scipy — numerical computation
- [add your own]

---

## HPC (University of Arizona)

### Quick Reference

| Purpose | Hostname |
|---------|----------|
| SSH login (bastion) | `hpc.arizona.edu` — type `shell` after login |
| File transfers | `filexfer.hpc.arizona.edu` — **ALWAYS** use this for rsync/scp |
| Web portal | `ood.hpc.arizona.edu` |

### Data Flow

```
Code: local → /home (rsync via filexfer)
Results: /groups ← compute jobs
Sync: /groups → local (rsync via filexfer) → delete from /groups
```

### Critical Rules
- **Never use the bastion for file transfers** (10 MB quota)
- **Never run computation on login nodes** (will be killed)
- **Results go to `/groups`** (500 GB) not `/home` (50 GB)
- **Set `MPLBACKEND=Agg`** in SLURM scripts
- **Use `squeue -r`** for array jobs (expands sub-tasks)
- **Use `python3`** not `python` (system python is 2.7)
- **Sync results locally, then delete from HPC**
