#!/usr/bin/env python3
"""Route pure-X forward/backward to audited specialists atop unchanged V22 left-expert model.

No actuator filtering, physics changes, runtime state or observation dimensional changes.
CPU ONNX branch parity is mandatory. Research simulation only.
"""
import argparse,copy,hashlib,json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto,helper,numpy_helper

def checked(path):
    m=onnx.load(str(path));onnx.checker.check_model(m,full_check=True)
    if len(m.graph.input)!=1 or len(m.graph.output)!=1:
        raise ValueError('Expected 1 input, 1 output')
    a,b=m.graph.input[0],m.graph.output[0]
    dims=lambda t:[d.dim_value for d in t.type.tensor_type.shape.dim]
    if (a.name,b.name)!=('observation','action') or dims(a)!=[1,75] or dims(b)!=[1,10] or \
       a.type.tensor_type.elem_type!=TensorProto.FLOAT or b.type.tensor_type.elem_type!=TensorProto.FLOAT:
        raise ValueError('Expected float32 observation[1,75] -> action[1,10]')
    if (len(m.opset_import)!=1 or m.opset_import[0].domain not in ('','ai.onnx')
        or m.opset_import[0].version!=17 or m.ir_version!=9 or m.functions or m.graph.sparse_initializer):
        raise ValueError('Unsupported source ONNX opset/IR/function format')
    return m

def combine(models):
    nodes=[];init=[]
    for label,m in models.items():
        names=set()
        for n in m.graph.node:
            names.update(x for x in n.input if x)
            names.update(x for x in n.output if x)
        names.update(t.name for t in m.graph.initializer)
        names.discard('observation')
        ren={v:f'v28_{label}__{v}' for v in names}
        for n in m.graph.node:
            t=copy.deepcopy(n)
            t.name=f'v28_{label}__{n.name}' if n.name else ''
            t.input[:]=[ren.get(x,x) for x in n.input]
            t.output[:]=[ren.get(x,x) for x in n.output]
            nodes.append(t)
        for tensor in m.graph.initializer:
            t=copy.deepcopy(tensor)
            t.name=ren[t.name]
            init.append(t)
    current='v28_base__action'
    if len(models)>1:
        for index,key in [(6,'vx'),(7,'vy'),(8,'wz')]:
            init.append(numpy_helper.from_array(np.array([index],dtype=np.int64),f'v28_{key}_idx'))
            nodes.append(helper.make_node('Gather',['observation',f'v28_{key}_idx'],[f'v28_{key}'],axis=1))
        for key,value in [('v28_eps',.01),('v28_minus_eps',-.01)]:
            init.append(numpy_helper.from_array(np.array([value],dtype=np.float32),key))
        nodes += [helper.make_node('Abs',['v28_vy'],['v28_vy_abs']),
                  helper.make_node('Abs',['v28_wz'],['v28_wz_abs']),
                  helper.make_node('Less',['v28_vy_abs','v28_eps'],['v28_no_y']),
                  helper.make_node('Less',['v28_wz_abs','v28_eps'],['v28_no_wz']),
                  helper.make_node('And',['v28_no_y','v28_no_wz'],['v28_pure_x'])]
    if 'forward' in models:
        nodes += [helper.make_node('Greater',['v28_vx','v28_eps'],['v28_x_pos']),
                  helper.make_node('And',['v28_x_pos','v28_pure_x'],['v28_forward_mask']),
                  helper.make_node('Where',['v28_forward_mask','v28_forward__action',current],['v28_after_forward'])]
        current='v28_after_forward'
    if 'backward' in models:
        nodes += [helper.make_node('Less',['v28_vx','v28_minus_eps'],['v28_x_neg']),
                  helper.make_node('And',['v28_x_neg','v28_pure_x'],['v28_backward_mask']),
                  helper.make_node('Where',['v28_backward_mask','v28_backward__action',current],['v28_after_backward'])]
        current='v28_after_backward'
    nodes.append(helper.make_node('Identity',[current],['action']))
    g=helper.make_graph(nodes,'miniduck_v28_straight_line_experts',
        [helper.make_tensor_value_info('observation',TensorProto.FLOAT,[1,75])],
        [helper.make_tensor_value_info('action',TensorProto.FLOAT,[1,10])],init)
    out=helper.make_model(g,opset_imports=[helper.make_opsetid('',17)],ir_version=9)
    onnx.checker.check_model(out,full_check=True)
    return out

def verify(model,actors):
    opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
    def sess(m):return ort.InferenceSession(m.SerializeToString(),opts,providers=['CPUExecutionProvider'])
    chosen=sess(model);solo={k:sess(m) for k,m in actors.items()}
    rng=np.random.default_rng(20261128)
    cmds=[(0,0,0),(.04,0,0),(.065,0,0),(-.04,0,0),(-.07,0,0),
          (0,.06,0),(0,-.06,0),(0,0,.25),(0,0,-.25),
          (-.04,.02,0),(.04,0,.25),(-.04,0,.25)]
    biggest=0.;num=0
    for cmd in cmds:
        for _ in range(6):
            obs=(rng.normal(size=(1,75))*.15).astype(np.float32)
            obs[0,6:9]=cmd
            vx,vy,wz=cmd
            target='base'
            if vx>.01 and abs(vy)<.01 and abs(wz)<.01 and 'forward' in solo:target='forward'
            elif vx<-.01 and abs(vy)<.01 and abs(wz)<.01 and 'backward' in solo:target='backward'
            pred=solo[target].run(['action'],{'observation':obs})[0]
            actual=chosen.run(['action'],{'observation':obs})[0]
            if not np.isfinite(actual).all() or not np.isfinite(pred).all():raise ValueError('Nonfinite ONNX actions')
            err=float(np.max(np.abs(actual-pred)));biggest=max(biggest,err);num+=1
            if err>2e-5:raise AssertionError(f'ONNX route mismatch {target} {cmd}: {err}')
    return dict(samples=num,max_abs_error=biggest,provider='CPUExecutionProvider')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--validation-root',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists() or a.output.with_suffix('.json').exists():raise FileExistsError(a.output)
    sel=json.loads(a.selection.read_text())['selected']
    paths={'base':a.baseline}
    for skill in ('forward','backward'):
        if sel[skill] is not None:
            paths[skill]=a.validation_root/sel[skill]['label']/'policy.onnx'
    if len(paths)==1:raise ValueError('No experts selected; use V22 directly')
    actors={k:checked(v) for k,v in paths.items()}
    merged=combine(actors)
    parity=verify(merged,actors)
    payload=merged.SerializeToString()
    meta=json.loads(a.baseline.with_suffix('.json').read_text())
    meta.update(checkpoint='V28 command-routed straight-line experts on V22',
        onnx_sha256=hashlib.sha256(payload).hexdigest(),export_parity=parity,
        hardware_accepted=False,diagnostic_only=True,
        v28_routing=dict(pure_positive_x_forward=sel['forward']['checkpoint'] if sel['forward'] else None,
            pure_negative_x_backward=sel['backward']['checkpoint'] if sel['backward'] else None,
            preserved_v22_left_expert=True,other_directions_remain_v22=True,
            baseline_sha256=hashlib.sha256(a.baseline.read_bytes()).hexdigest(),
            requires_original_816_guard=True))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_bytes(payload)
    a.output.with_suffix('.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
    print('V28 composed: routes',list(paths),'parity',parity)
if __name__=='__main__':main()
