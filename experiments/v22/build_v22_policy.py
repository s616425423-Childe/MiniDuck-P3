#!/usr/bin/env python3
"""Compose a single 75->10 ONNX policy from checked expert actors.

This is deterministic command-gated expert routing, NOT neural distillation.
The complete course evaluator remains unchanged. Research simulation only.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def _checked(path):
    model=onnx.load(str(path))
    onnx.checker.check_model(model,full_check=True)
    if (len(model.graph.input)!=1 or len(model.graph.output)!=1 or
        model.graph.input[0].name!='observation' or model.graph.output[0].name!='action'):
        raise ValueError('Only audited one-input one-output ONNX actors are supported')
    shapes=[]
    for value in (model.graph.input[0],model.graph.output[0]):
        shape=[d.dim_value for d in value.type.tensor_type.shape.dim]
        shapes.append(shape)
        if value.type.tensor_type.elem_type!=TensorProto.FLOAT:raise ValueError('Non-float actor')
    if shapes!=[[1,75],[1,10]]:raise ValueError('Only 75->10 batch-1 actor supported: '+str(shapes))
    if (len(model.opset_import)!=1 or model.opset_import[0].domain not in ('','ai.onnx')
       or model.opset_import[0].version!=17 or model.ir_version!=9):
        raise ValueError('Unexpected ONNX opset/IR; refusal prevents malformed graph')
    if model.functions or model.graph.sparse_initializer:
        raise ValueError('Unsupported advanced operator structure')
    return model


def combine(models):
    """Prefix each complete actor graph, keeping shared original input."""
    nodes=[];inits=[]
    for name,model in models.items():
        vals=set()
        for node in model.graph.node:
            vals.update(x for x in node.input if x)
            vals.update(x for x in node.output if x)
        vals.update(t.name for t in model.graph.initializer)
        vals.discard('observation')
        rename={v:f'{name}__{v}' for v in vals}
        for node in model.graph.node:
            n=copy.deepcopy(node)
            n.name=f'{name}__{n.name}' if n.name else ''
            n.input[:]=[rename.get(x,x) for x in n.input]
            n.output[:]=[rename.get(x,x) for x in n.output]
            nodes.append(n)
        for tensor in model.graph.initializer:
            t=copy.deepcopy(t);t.name=rename[t.name];inits.append(t)
    current='base__action'
    # Select the special skills only for pure-axis commands; all others use V18.
    # Gather produces [1,1], exactly broadcastable to [1,10] in Where.
    if 'backward' in models or 'left' in models:
        for idx,key in [(6,'vx'),(7,'vy'),(8,'wz')]:
            inits.append(numpy_helper.from_array(np.array([idx],dtype=np.int64),f'{key}_index'))
            nodes.append(helper.make_node('Gather',['observation',f'{key}_index'],[key],axis=1))
        for key,val in [('zero_eps',.01),('negative_eps',-.01)]:
            inits.append(numpy_helper.from_array(np.array([val],dtype=np.float32),key))
        nodes += [helper.make_node('Abs',['vy'],['vy_abs']),
                  helper.make_node('Abs',['vx'],['vx_abs']),
                  helper.make_node('Abs',['wz'],['wz_abs']),
                  helper.make_node('Less',['vy_abs','zero_eps'],['pure_x_y']),
                  helper.make_node('Less',['vx_abs','zero_eps'],['pure_y_x']),
                  helper.make_node('Less',['wz_abs','zero_eps'],['pure_xy_yaw'])]
    if 'left' in models:
        nodes += [helper.make_node('Greater',['vy','zero_eps'],['left_positive']),
                  helper.make_node('And',['left_positive','pure_y_x'],['left_no_x']),
                  helper.make_node('And',['left_no_x','pure_xy_yaw'],['left_mask']),
                  helper.make_node('Where',['left_mask','left__action',current],['routed_left'])]
        current='routed_left'
    if 'backward' in models:
        nodes += [helper.make_node('Less',['vx','negative_eps'],['back_negative']),
                  helper.make_node('And',['back_negative','pure_x_y'],['back_no_y']),
                  helper.make_node('And',['back_no_y','pure_xy_yaw'],['back_mask']),
                  helper.make_node('Where',['back_mask','backward__action',current],['routed_back'])]
        current='routed_back'
    nodes.append(helper.make_node('Identity',[current],['action']))
    graph=helper.make_graph(nodes,'miniduck_v22_command_gated_experts',
           [helper.make_tensor_value_info('observation',TensorProto.FLOAT,[1,75])],
           [helper.make_tensor_value_info('action',TensorProto.FLOAT,[1,10])],inits)
    output=helper.make_model(graph,opset_imports=[helper.make_opsetid('',17)],ir_version=9)
    onnx.checker.check_model(output,full_check=True)
    return output


def parity(model,src,selection):
    opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
    joint=ort.InferenceSession(model.SerializeToString(),opts,providers=['CPUExecutionProvider'])
    solo={k:ort.InferenceSession(v.SerializeToString(),opts,providers=['CPUExecutionProvider'])
          for k,v in src.items()}
    rng=np.random.default_rng(20261118)
    error=0.
    probes=[]
    for cmd in [(0,0,0),(.04,0,0),(-.04,0,0),(0,.06,0),(0,-.06,0),
                (0,0,.25),(0,0,-.25),(-.04,.02,0)]:
        for _ in range(5):
            obs=rng.standard_normal((1,75)).astype(np.float32)*.1
            obs[0,6:9]=cmd
            probes.append(obs)
    for obs in probes:
        vx,vy,wz=map(float,obs[0,6:9])
        expected='base'
        if 'backward' in solo and vx<-.01 and abs(vy)<.01 and abs(wz)<.01:expected='backward'
        elif 'left' in solo and vy>.01 and abs(vx)<.01 and abs(wz)<.01:expected='left'
        a=solo[expected].run(['action'],{'observation':obs})[0]
        b=joint.run(['action'],{'observation':obs})[0]
        e=float(np.max(np.abs(a-b))); error=max(error,e)
        if e>2e-5:raise AssertionError(f'ONNX branch parity failure {expected}: {e}')
    return {'samples':len(probes),'max_abs_error':error}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--validation-root',required=True,type=Path)
    ap.add_argument('--baseline-onnx',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    x=ap.parse_args()
    selection=json.loads((x.validation_root/'selection.json').read_text())
    paths={'base':x.baseline_onnx}
    for skill,item in selection['selected'].items():
        if item is not None:
            paths[skill]=x.validation_root/item['label']/'policy.onnx'
    if x.output.exists() or x.output.with_suffix('.json').exists():
        raise FileExistsError('Refusing to overwrite a policy')
    actors={k:_checked(p) for k,p in paths.items()}
    # If no specialist was validated, copy the audited original V18 bytes.
    model=combine(actors) if len(actors)>1 else actors['base']
    eq=parity(model,actors,selection)
    payload=model.SerializeToString()
    contract=json.loads(x.baseline_onnx.with_suffix('.json').read_text())
    contract.update(checkpoint='V22 command-routed experts (see v22_routing)',
      onnx_sha256=hashlib.sha256(payload).hexdigest(),export_parity=eq,
      hardware_accepted=False,diagnostic_only=True,
      v22_routing={'method':'command-gated expert ensemble; not distillation',
                   'command_indices':[6,7,8],
                   'backward_expert':selection['selected']['backward']['checkpoint'] if selection['selected']['backward'] else None,
                   'left_expert':selection['selected']['left']['checkpoint'] if selection['selected']['left'] else None,
                   'base_checkpoint':selection['baseline_source'] if 'baseline_source' in selection else 'V18 final',
                   'development_evidence':str(x.validation_root/'selection.json')})
    x.output.parent.mkdir(parents=True,exist_ok=True)
    x.output.write_bytes(payload)
    x.output.with_suffix('.json').write_text(json.dumps(contract,indent=2)+'\n')
    print('V22 ONNX integrated policy:',x.output,'experts:',list(actors),'parity:',eq)

if __name__=='__main__':main()
