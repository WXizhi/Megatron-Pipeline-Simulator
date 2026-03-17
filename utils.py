import re,glob
import os
import pandas as pd

def format_duration(duration_ns):
    """
    Convert nanosecond duration to a human-readable format similar to Perfetto UI
    
    Args:
        duration_ns: duration in nanoseconds
        
    Returns:
        str: formatted time string (e.g., "86.00 ms", "288.50 us", "389.00 ns")
    """
    if pd.isna(duration_ns):
        return "N/A"
    duration_ns=float(duration_ns)
    # Conversion rules (from large to small, keep two decimal places)
    if duration_ns>=1_000_000_000:
        value=duration_ns/1_000_000_000
        return f"{value:.2f} s"
    elif duration_ns>=1_000_000:
        value=duration_ns/1_000_000
        return f"{value:.2f} ms"
    elif duration_ns>=1_000:
        value=duration_ns/1_000
        return f"{value:.2f} us"
    else:
        return f"{duration_ns:.2f} ns"

def extract_and_validate_parallel_config(root_dir):
    """
    Return configuration data and rank directories corresponding to complete PP Groups
    Args:
        root_dir: root directory path
    Returns:
        tuple: (config_data, complete_pp_groups_with_paths, complete_model_groups_with_paths) or (None, None, None)
            - config_data: dict containing TP, PP, DP, EP config info and various groups
            - complete_pp_groups_with_paths: list of rank directories for complete PP Groups
            - complete_model_groups_with_paths: dict of PP Groups organized by model_group_id
    """
    # Step 1: locate config file
    search_patterns=[os.path.join(root_dir,'unique_parallel_groups*.txt'),os.path.join(os.path.dirname(root_dir),'unique_parallel_groups*.txt')]
    config_files=[f for pattern in search_patterns for f in glob.glob(pattern)]
    if not config_files:
        print(f"⚠ Warning: 'unique_parallel_groups' config file not found")
        print(f"  searched directories: {root_dir} and {os.path.dirname(root_dir)}")
        print(f"  will fallback to single-rank processing, skip PP Group aggregation analysis")
        return None,None,None
    # Step 2: extract all rank IDs
    rank_ids=sorted({int(match.group(1)) for file in os.listdir(root_dir) if (match:=re.search(r'rank[_]?(\d+)[._]',file))})
    # Step 3: read config file
    with open(config_files[0],'r') as f:
        content=f.read()
    # Step 3.1: extract scalar values
    def extract_int(patterns):
        for pat in patterns:
            if m:=re.search(pat,content):
                return int(m.group(1))
        return None
    config_data={'TP':extract_int([r"TP \(Tensor Parallel\) Size: (\d+)",r"TP Size: (\d+)"]),'PP':extract_int([r"PP \(Pipeline Parallel\) Size: (\d+)",r"PP Size: (\d+)"]),'DP':extract_int([r"DP \(Data Parallel\) Size: (\d+)",r"DP Size: (\d+)"]),'EP':extract_int([r"EP \(Expert Parallel\) Size: (\d+)",r"EP Size: (\d+)"]),'CP':extract_int([r"CP \(Context Parallel\) Size: (\d+)",r"CP Size: (\d+)"]),'World Size':extract_int([r"World Size\s*:\s*(\d+)"]),'TP Groups':[],'PP Groups':[],'DP Groups':[],'EP Groups':[],'Full Model Rank Groups':[]}
    # Step 3.2: extract group sections
    def extract_groups(section_patterns):
        for sec_pat in section_patterns:
            patterns=[rf"{sec_pat}:?\s*\n-+\s*\n(.*?)(?=\n\n[A-Z][A-Z \(\)]+:?\s*\n-+)",rf"{sec_pat}:?\s*\n-+\s*\n(.*?)(?=\nTotal )",rf"{sec_pat}:?\s*\n-+\s*\n(.*?)(?=\Z)"]
            for pattern in patterns:
                if m:=re.search(pattern,content,flags=re.S|re.MULTILINE):
                    block=m.group(1).strip()
                    # filter out lines starting with "Total", keep only "Group X:" format lines
                    filtered_lines=[line for line in block.split('\n') if re.match(r'^\s*(?:TP |PP |DP |EP |Model )?Group\s+\d+:',line)]
                    groups=re.findall(r'^(?:TP |PP |DP |EP |Model )?Group\s+\d+:\s*\[([^\]]+)\]','\n'.join(filtered_lines),re.MULTILINE)
                    return [[int(x.strip()) for x in g.split(',') if x.strip()] for g in groups]
        return []
    config_data['TP Groups']=extract_groups([r"UNIQUE TP GROUPS",r"TENSOR PARALLEL \(TP\) GROUPS"])
    config_data['PP Groups']=extract_groups([r"UNIQUE PP GROUPS",r"PIPELINE PARALLEL \(PP\) GROUPS"])
    config_data['DP Groups']=extract_groups([r"UNIQUE DP GROUPS",r"DATA PARALLEL \(DP\) GROUPS"])
    config_data['EP Groups']=extract_groups([r"UNIQUE EP GROUPS",r"EXPERT PARALLEL \(EP\) GROUPS",r"EXPERT GROUPS"])
    # Step 3.3: extract Full Model Rank Groups
    if m:=re.search(r"FULL MODEL RANK GROUPS.*?\n-+\s*\n.*?\n-+\s*\n(.*?)(?=\n\nTotal\s|$)",content,flags=re.S):
        full_model_groups=[{"group_id":int(gid),"ranks":[int(x.strip()) for x in ranks.split(',') if x.strip()]} for gid,ranks in re.findall(r"^Group\s+(\d+):\s*\[([^\]]+)\]",m.group(1).strip(),re.MULTILINE)]
        config_data['Full Model Rank Groups']=full_model_groups
    # Step 4: build rank-to-folder mapping
    rank_set=set(rank_ids)
    rank_to_folder={int(match.group(1)):os.path.join(root_dir,folder) for folder in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir,folder)) and 'kernel_analysis' in folder if (match:=re.search(r'rank[_]?(\d+)[._]',folder))}
    # Step 5: complete PP Groups
    complete_pp_groups_with_paths=[{'pp_group':pp_group,'paths':[rank_to_folder[rank] for rank in pp_group]} for pp_group in config_data['PP Groups'] if all(rank in rank_set and rank in rank_to_folder for rank in pp_group) if len([rank_to_folder[rank] for rank in pp_group])==len(pp_group)]
    # Step 6: complete Full Model Groups split by PP Groups
    complete_model_groups_with_paths={}
    pp_groups=config_data['PP Groups']
    if pp_groups:
        for model_group in config_data['Full Model Rank Groups']:
            model_ranks=model_group['ranks']
            if all(rank in rank_set and rank in rank_to_folder for rank in model_ranks):
                model_group_id=model_group['group_id']
                complete_model_groups_with_paths[model_group_id]=[{'pp_group_idx':pp_idx,'pp_group':pp_group,'paths':[rank_to_folder[rank] for rank in pp_group]} for pp_idx,pp_group in enumerate(pp_groups) if all(rank in model_ranks for rank in pp_group) if len([rank_to_folder[rank] for rank in pp_group if rank in rank_to_folder])==len(pp_group)]
    return config_data,complete_pp_groups_with_paths,complete_model_groups_with_paths