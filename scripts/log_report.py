"""Log measured JSON reports and provenance to a private W&B project."""
import argparse
from collections import Counter
import json
from pathlib import Path
import wandb
from wandb.apis._generated import CREATE_PROJECT_GQL, UpsertModelInput
from cexsearch.provenance import git_state

parser=argparse.ArgumentParser()
parser.add_argument('--project',required=True)
parser.add_argument('--name',required=True)
parser.add_argument('--report',type=Path,required=True)
parser.add_argument('--artifact-file',type=Path,action='append',default=[])
parser.add_argument('--history-file',type=Path,help='Optional Trainer log history to plot by optimizer step')
args=parser.parse_args()
artifact_paths=[args.report,*args.artifact_file,*([args.history_file] if args.history_file else [])]
for path in artifact_paths:
    if not path.is_file():raise ValueError('Missing artifact file: '+str(path))
basename_counts=Counter(path.name for path in artifact_paths)
artifact_files={f'{index:03d}-{path.name}' if basename_counts[path.name]>1 else path.name:path
                for index,path in enumerate(artifact_paths)}
if len(artifact_files)!=len(artifact_paths):raise ValueError('Artifact naming collision')
api=wandb.Api()
# W&B 0.30 public create_project does not expose access; use the installed
# generated schema to explicitly establish private visibility before uploading.
request=UpsertModelInput(name=args.project,entity_name='mohamedsobhi777',access='PRIVATE')
api._service_api.execute_graphql(CREATE_PROJECT_GQL,{'input':request.model_dump()})
report=json.loads(args.report.read_text())
with wandb.init(entity='mohamedsobhi777',project=args.project,name=args.name,
                job_type=report.get('role','research-report'),config={'provenance':git_state(),'report':str(args.report)},
                settings=wandb.Settings(save_code=False)) as run:
    def flatten(value, prefix=''):
        metrics={}
        for key,item in value.items():
            name=f'{prefix}/{key}' if prefix else key
            if isinstance(item,dict): metrics.update(flatten(item,name))
            elif isinstance(item,(int,float)) and not isinstance(item,bool): metrics[name]=item
        return metrics
    metrics=flatten(report)
    run.log(metrics)
    if args.history_file:
        history=json.loads(args.history_file.read_text())
        by_step={}
        for event in history:
            step=event.get('step')
            if not isinstance(step,int) or step<1:raise ValueError('History requires positive integer optimizer steps')
            by_step.setdefault(step,{}).update({f'train/{key}':value for key,value in event.items()
                if key!='step' and isinstance(value,(int,float)) and not isinstance(value,bool)})
        for step,values in sorted(by_step.items()):run.log(values,step=step)
        run.summary.update({'history_records':len(history),'history_steps':len(by_step)})
    run.summary.update({'role':report.get('role','research-report'),'report_file':args.report.name})
    artifact=wandb.Artifact(args.name,type='research-report',metadata={'role':report.get('role','research-report'),'source_paths':{name:str(path) for name,path in artifact_files.items()}})
    for name,path in artifact_files.items():
        artifact.add_file(str(path),name=name)
    run.log_artifact(artifact)
    print('RUN_URL='+run.url,flush=True)
