"""Plot saved checkpoint evidence; no new experiment or parameter selection."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/assessment_freeze/20261107'
def rows(path):
    with (ROOT/path).open(newline='') as f:return list(csv.DictReader(f))
def main():
    source='reports/source_validity/20261106/summary.csv'
    validity=rows(source)
    primary=next(r for r in validity if r['scenario']=='confirmed' and float(r['window'])==2)
    sustained='reports/sustained_assessment/20261106/summary.csv'
    matrix=rows(sustained)
    target=next(r for r in matrix if float(r['window'])==2 and r['mapping_family']=='known' and r['category']=='target')
    wrong=next(r for r in matrix if float(r['window'])==2 and r['mapping_family']=='supplied_offset' and r['category']=='negative')
    exact=next(r for r in matrix if float(r['window'])==2 and r['mapping_family']=='known' and r['category']=='negative')
    f=lambda r,k:float(r[k])
    claims=[]
    def add(name,value,numerator,denominator,formula,src,scope):
        claims.append(dict(metric=name,value=value,numerator=numerator,denominator=denominator,formula=formula,source=src,scope=scope))
    add('qualified_real_component_seconds',f(primary,'retained_seconds'),f(primary,'retained_seconds'),'','original - cut - unknown - fragmented',source,'Confirmed cuts,2s,fixed saved maps; not accuracy')
    add('qualified_real_episodes',f(primary,'retained_episodes'),f(primary,'retained_episodes'),'','count surviving contiguous episodes',source,'Real candidate output; not confirmed errors')
    add('real_output_removed_component_seconds',f(primary,'original_seconds')-f(primary,'retained_seconds'),f(primary,'original_seconds')-f(primary,'retained_seconds'),'','2.8 cut +0.4 unknown',source,'No estimate of total causal damage')
    add('known_clock_sustained_recall_percent',100*f(target,'sustained_matched')/f(target,'sustained_true_count'),f(target,'sustained_matched'),f(target,'sustained_true_count'),'100 * matched / sustained truth events',sustained,'New window controls,2s,target; not same matrix as October68.1%')
    add('known_clock_native_recovery_percent',100*f(target,'intersection_seconds')/f(target,'true_seconds'),f(target,'intersection_seconds'),f(target,'true_seconds'),'100 * same-sign overlap / native true duration',sustained,'Native duration denominator unchanged by sustained definition')
    add('wrong_clock_false_component_seconds',f(wrong,'false_seconds'),f(wrong,'false_seconds'),f(wrong,'eligible_component_seconds'),'sum reported duration on unchanged negative controls',sustained,'Supplied+0.5s clock,2s; not real-world error rate')
    add('wrong_clock_false_episodes',f(wrong,'predicted_count'),f(wrong,'predicted_count'),'','count on unchanged negative controls',sustained,'Supplied+0.5s clock,2s')
    with (OUT/'presentation_numbers.csv').open('w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=list(claims[0]),lineterminator='\n');w.writeheader();w.writerows(claims)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,3,figsize=(15,4.6),layout='constrained')
    values=[f(primary,'original_seconds'),f(primary,'retained_seconds')]
    ax[0].bar(['Original','Source-qualified'],values,color=['#8a9caa','#23796c']);ax[0].set_ylim(0,190)
    ax[0].set_ylabel('Emitted component-seconds');ax[0].set_title('Real output retained (2 s)')
    for i,v in enumerate(values):ax[0].text(i,v+3,f'{v:.1f}',ha='center')
    ax[0].text(.5,.08,'Removed: 2.8 cut + 0.4 unknown',ha='center',transform=ax[0].transAxes,fontsize=10)
    recall=100*f(target,'sustained_matched')/f(target,'sustained_true_count')
    ax[1].bar(['Known-clock targets'],[recall],color='#c29447',width=.5);ax[1].set_ylim(0,105)
    ax[1].axhline(80,color='#9a3941',linestyle='--');ax[1].text(.02,83,'80% predeclared screen',color='#9a3941',transform=ax[1].get_yaxis_transform(),fontsize=10)
    ax[1].text(0,recall+2,'24 / 36 = 66.7%',ha='center');ax[1].set_ylabel('Sustained-event recall (%)');ax[1].set_title('Recall screen still fails (Nov 6)')
    vals=[f(exact,'false_seconds'),f(wrong,'false_seconds')]
    ax[2].bar(['Known clock','Supplied +0.5 s'],vals,color=['#23796c','#9a3941']);ax[2].set_ylim(0,48)
    for i,v in enumerate(vals):ax[2].text(i,v+1,f'{v:.1f}',ha='center')
    ax[2].set_ylabel('False component-seconds');ax[2].set_title('Unchanged negative controls (2 s)')
    fig.suptitle('Different evidence sets: real output retention | controlled recovery | controlled clock stress',fontsize=12)
    fig.savefig(OUT/'weekly_summary.png',dpi=160);fig.savefig(OUT/'weekly_summary.svg');plt.close(fig)
    svg=OUT/'weekly_summary.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8',newline='\n')
    print('Saved evidence-derived presentation numbers and PNG/SVG')
if __name__=='__main__':main()
