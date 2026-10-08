import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
import { Presentation, PresentationFile, FileBlob } from '@oai/artifact-tool';

const root = 'C:/Users/poletti/OneDrive - vki.ac.be/Documents/ChatGPT/Gliding';
const build = path.join(root, 'tmp/twin_diagram_build');
const out = path.join(root, 'NOTES/twin_diagram');
const reference = path.join(root, 'NOTES/controller_diagram/gliding_controller_diagram.pptx');
const referenceSha256 = createHash('sha256').update(await fs.readFile(reference)).digest('hex');
// Validate a byte-identical local copy when PowerPoint locks the open reference.
const validationReference = path.join(build,'reference-copy.pptx');
await fs.writeFile(validationReference,await fs.readFile(reference));
const skill = 'C:/Users/poletti/.codex/plugins/cache/openai-primary-runtime/presentations/26.909.12148/skills/presentations';
const python = 'C:/Users/poletti/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe';
const { resolvePresentationFont, finalizePresentation } = await import(pathToFileURL(path.join(skill, 'container_tools/artifact_tool_utils.mjs')));
const font = resolvePresentationFont({fontFamily:'Arial'});
const sourceDeck = await PresentationFile.importPptx(await FileBlob.load(reference));
await fs.writeFile(path.join(build, 'reference.inspect.ndjson'), (await sourceDeck.inspect({kind:'slide,textbox,layout',maxChars:30000})).ndjson);
const p = Presentation.create({slideSize:{width:1600,height:900}});
const C = {ink:'#152C3E',muted:'#536574',control:'#195FA2',cf:'#EDF5FC',plant:'#157866',pf:'#EDF7F3',twin:'#70589A',tf:'#F3F0F8',line:'#536574'};
let seq=0;
function text(s,t,x,y,w,h,size=25,color=C.ink,bold=false,align='left') {
 const a=s.shapes.add({geometry:'textbox',name:`text-${++seq}`,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 a.text=t;
 a.text.style={typeface:font,fontSize:size,color,bold,alignment:align,verticalAlignment:'middle',autoFit:'none',insets:{left:0,right:0,top:0,bottom:0}};
 return a;
}
function box(s,title,body,x,y,w,h,color=C.control,fill=C.cf,bodySize=23) {
 const a=s.shapes.add({geometry:'rect',name:title,position:{left:x,top:y,width:w,height:h},fill,line:{fill:color,width:2}});
 text(s,title,x+14,y+12,w-28,42,28,color,true,'center');
 if(body)text(s,body,x+16,y+60,w-32,h-72,bodySize,C.ink,false,'center');
 return a;
}
function point(s,x,y) {
 return s.shapes.add({geometry:'rect',name:`anchor-${++seq}`,position:{left:x-.1,top:y-.1,width:.2,height:.2},fill:'none',line:{fill:'none',width:0}});
}
function route(s,pts,{color=C.line,dashed=false,arrow=true}={}) {
 const nodes=pts.map(([x,y])=>point(s,x,y));
 for(let i=1;i<nodes.length;i++)s.shapes.connect(nodes[i-1],nodes[i],{kind:'straight',line:{fill:color,width:2.4,style:dashed?'dashed':'solid'},...(arrow&&i===nodes.length-1?{tail:{type:'triangle',width:'med',length:'med'}}:{})});
}
function label(s,t,x,y,w,color=C.line,size=22,h=32) {text(s,t,x,y,w,h,size,color,false,'center');}
function slide(title,subtitle) {
 const s=p.slides.add();s.background.fill='#FFFFFF';
 text(s,title,48,35,1500,65,46,C.ink,true);
 text(s,subtitle,50,111,1490,62,25,C.muted);
 return s;
}
const sourceFiles=['CODE/SIMULATION/run_followLiftRef_mpc_multiactions.py','CODE/EXPERIMENT/followLift/MPC/experiment_twin.py'];
function notes(s,t) {s.speakerNotes.textFrame.setText(t+'\n\nLocal sources (reviewed 2026-10-01):\n'+sourceFiles.map(f=>path.join(root,f)).join('\n'));}

// 1. Main architecture, using the same native block style as the MPC/LQR deck.
{
 const s=slide('Follow-lift MPC and digital twinning','MPC uses a fixed twin during each experiment. Recorded data updates the twin for the next experiment.');
 text(s,'During experiment r',50,211,470,40,28,C.control,true);
 text(s,'Control update: 0.2 s     Prediction horizon: 1.5 s',705,211,840,40,23,C.muted,false,'right');
 box(s,'Reference','L_ref(t)',40,280,180,150,C.line,'#F6F8FA');
 box(s,'Follow-lift MPC','Twin rollout + optimizer\nApply the first action',330,280,330,150);
 box(s,'Fixed simulated plant','Pulse executor + wing\nFan lag + calibrated lift table',830,280,390,150,C.plant,C.pf);
 box(s,'Sensors','Encoder θₘ\nLoad cell Lₘ',1330,280,230,150,C.plant,C.pf);
 route(s,[[220,355],[330,355]]);label(s,'L_ref',224,310,102,C.line);
 route(s,[[660,355],[830,355]],{color:C.control});label(s,'Steps n*\nDuty U*',666,292,158,C.control,22,55);
 route(s,[[1220,355],[1330,355]],{color:C.plant});label(s,'θ, L',1221,309,108,C.plant);
 box(s,'State reconstruction','θₘ, estimated rate, motor angle\nKnown fan model gives U_eff',815,505,400,130,C.plant,C.pf,22);
 route(s,[[1390,430],[1390,570],[1215,570]],{color:C.plant});label(s,'θₘ',1270,531,95,C.plant);
 route(s,[[815,570],[575,570],[575,430]],{color:C.plant});label(s,'Estimated state',589,530,218,C.plant);
 route(s,[[750,355],[750,477],[1015,477],[1015,505]],{color:C.control});label(s,'Commands',811,438,225,C.control);
 box(s,'Digital twin','cᵣ, pᵣ fixed during run r',330,700,330,130,C.twin,C.tf);
 box(s,'Fit + validate','After each completed run',780,700,330,130,C.twin,C.tf);
 box(s,'Experiment log','θₘ, Lₘ, commands, time',1230,700,330,130,C.line,'#F6F8FA');
 route(s,[[1510,430],[1510,700]],{color:C.plant});text(s,'θₘ: 200 Hz\nLₘ: 100 Hz',1399,598,104,60,20,C.plant,false,'center');
 route(s,[[1015,635],[1015,664],[1350,664],[1350,700]],{color:C.line});label(s,'Command / fan history',1080,628,310,C.line,21);
 route(s,[[1230,765],[1110,765]],{color:C.twin});label(s,'Run data',1113,725,112,C.twin,21);
 route(s,[[780,765],[660,765]],{color:C.twin,dashed:true});label(s,'cᵣ₊₁, pᵣ₊₁',663,725,114,C.twin,21);
 route(s,[[420,700],[420,430]],{color:C.twin,dashed:true});text(s,'Model for\nnext run',264,580,145,65,23,C.twin,false,'right');
 text(s,'After run r',50,707,240,72,28,C.twin,true);
 text(s,'Measured lift updates the polar after the run. Encoder feedback and known commands initialize each MPC prediction.',50,846,1495,36,23,C.muted);
 notes(s,'The diagram represents the follow-lift simulation, without the separate gliding MPC/force-PI/inner-LQR architecture. MPC directly optimizes motor step counts and fan duty every 0.2 s over a 1.5 s horizon. The pulse executor rounds the selected count, clips it to [-20,20], and applies at most one 0.225-degree pulse per 5 ms plant step. Fan command is bounded to 30–50%. The plant is fixed: original calibrated bilinear lift table, original wing coefficients, and known fan lag. Both encoder and force signals have additive noise. Encoder samples are logged at 200 Hz; the polar identification tuples (angle, force, estimated effective duty) are selected at 100 Hz. State reconstruction uses measured angle, a linear regression over five recent encoder samples for angular rate, integrated executed pulses for motor angle, and the known fan model for effective duty. Measured lift is not a direct MPC input. Parameters are frozen for each episode and updated only after completed episodes. The lower arrows indicate parameter handoff, with independent acceptance of wing and polar changes. Default duration is 15 s. The repetition count and noise level are configurable and omitted.');
}

// 2. Measurement-based parameter identification and independent update gates.
{
 const s=slide('After-run identification and update','Each fit uses the previous twin as a prior and validates its proposed update on later samples.');
 box(s,'Completed run r','Encoder and lift samples\nExecuted motor history\nEstimated effective duty',45,350,280,220,C.line,'#F6F8FA',23);
 text(s,'First 75% of samples: fit',480,190,620,40,27,C.twin,true,'center');
 box(s,'Lift polar fit','c* = arg min [‖Φc − Lₘ‖²/N + 0.01‖c − cᵣ‖²]\nInputs: θₘ, U_eff estimate, Lₘ',480,245,630,165,C.twin,C.tf,23);
 box(s,'Wing dynamics fit','p*, v₀* = arg min [angle replay error + prior penalty]\np = [a₀, a₁, b₀, b₁],  input: executed m(t)',480,470,630,165,C.twin,C.tf,22);
 route(s,[[325,418],[400,418],[400,327],[480,327]],{color:C.twin});
 route(s,[[325,505],[400,505],[400,552],[480,552]],{color:C.twin});
 box(s,'Blend + validate','q⁺ = qᵣ + β(q* − qᵣ)\nβₚ = 0.25,  βc ≤ 0.25\n\nLast 25%: RMSE improves >1%\nExcitation and stability checks',1210,295,350,325,C.twin,C.tf,23);
 route(s,[[1110,327],[1160,327],[1160,365],[1210,365]],{color:C.twin});label(s,'c*',1111,284,98,C.twin);
 route(s,[[1110,552],[1160,552],[1160,550],[1210,550]],{color:C.twin});label(s,'p*',1111,506,98,C.twin);
 text(s,'Accept c and p\nindependently',1200,643,320,65,23,C.twin,false,'center');
 box(s,'Next experiment r + 1','Accepted update, otherwise keep the previous coefficients',480,726,630,108,C.control,C.cf,22);
 route(s,[[1385,620],[1385,634],[1540,634],[1540,780],[1110,780]],{color:C.twin,dashed:true});
 text(s,'Wing fitting replays the 5 ms simulator dynamics against encoder angles. It does not differentiate noisy measurements.',50,850,1500,34,23,C.muted);
 notes(s,'The chronological 75/25 split is applied separately to each identification dataset after domain/validity handling. Polar basis Phi=[1,x,x^2,z,xz,z^2], x=theta/15 degrees, z=(effective duty-40)/10. The ridge objective is mean squared lift error plus 0.01 times squared distance to the previous coefficients. Polar data must have >=30 samples, >=2-degree pitch span and >=2-percentage-point duty span, with feature condition number <=1e4. The candidate polar update uses beta=min(0.25, max(5 gf,0.25*range(measured lift))/max(abs(Phi*(c*-c_r)))). Wing fitting minimizes mean squared angle replay error normalized by the angle scale s_y, plus (0.03)^2 times squared scaled parameter change. It also fits initial angular velocity v0. The simulator branch uses integration=semi_implicit and the same 0.005 s dynamics. It checks raw sample rate, excitation, bounds, data-Jacobian conditioning, finite values and discrete stability. The wing blend is 0.25. Each blended candidate must have held-out RMSE strictly below 0.99 times the prior RMSE; otherwise that parameter block stays unchanged. The symbol q denotes either c or p, not one jointly fitted vector. Aborted runs are not fitted. No unobserved plant truth is passed as a fit target.');
}

// 3. True plant and predictive twin model roles, including equations.
{
 const s=slide('Fixed plant and adaptable prediction models','The twin starts with deliberately perturbed coefficients. Only its lift and wing parameters change.');
 text(s,'Simulated plant',325,185,530,42,29,C.plant,true,'center');
 text(s,'Digital twin used by MPC',990,185,565,42,29,C.twin,true,'center');
 text(s,'Lift polar',45,284,240,55,28,C.ink,true);
 box(s,'Calibrated table','L = table_interp(θ, U_eff)\nOriginal calibration stays fixed',325,245,530,160,C.plant,C.pf,25);
 box(s,'Six fitted coefficients','L̂ = c₀ + c₁x + c₂x² + c₃z + c₄xz + c₅z²\nx = θ/15°,  z = (U_eff − 40)/10',990,245,565,160,C.twin,C.tf,24);
 text(s,'Wing dynamics',45,501,245,55,28,C.ink,true);
 box(s,'Fixed wing parameters','θ̈ + a₁θ̇ + a₀θ = b₀m + b₁ṁ\np_plant stays fixed',325,463,530,165,C.plant,C.pf,25);
 box(s,'Four fitted coefficients','Same equation, with pᵣ = [a₀, a₁, b₀, b₁]\nSame 5 ms semi-implicit integration',990,463,565,165,C.twin,C.tf,24);
 text(s,'Fan dynamics',45,724,240,55,28,C.ink,true);
 box(s,'Known fan model in plant and twin','τ U̇_eff + U_eff = U_cmd,     τ = 2.6 s,     30% ≤ U_cmd ≤ 50%',325,691,1230,120,C.line,'#F6F8FA',26);
 text(s,'L is lift in gram-force. m is motor angle. The fan dynamics stay fixed throughout the twinning process.',50,850,1500,34,23,C.muted);
 notes(s,'Original plant wing vector [a0,a1,b0,b1]=[109.44^2,2*0.029*109.44,109.44^2,-5.12]=[11977.1136,6.34752,11977.1136,-5.12]. The plant polar is the no-flow-corrected load-cell calibration 37, bilinearly interpolated and clipped to its grid. It is not the compressed polynomial shown for the twin. The twin polynomial uses angle clipped to +/-15 degrees and fan duty clipped to 30–50%. The current initialization multiplies plant wing coefficients by [0.85,1.30,1.15,0.70]. Its polar starts from a least-squares compression of the true table within +/-15 degrees, multiplied by [1.30,0.70,1.25,0.80,0.75,1.30] and shifted by +5 gf in c0. Thus this is a controlled synthetic initial mismatch, rather than an independently measured prior. These initialization choices are configurable. The differential equation gives the mechanical model; simulation, prediction and wing identification use the semi-implicit 5 ms recurrence, rather than an exact continuous-time integration. Fan lag tau=2.6 s and dead time td=0 are known and not identified. No guarantee is made that all fitted coefficients converge uniquely; b1 may be weakly identified.');
}

await fs.mkdir(out,{recursive:true});
const candidate=path.join(build,'candidate.pptx');
await(await PresentationFile.exportPptx(p)).save(candidate);
for(let i=0;i<p.slides.items.length;i++) {
 const png=await p.export({slide:p.slides.items[i],format:'png',scale:1});
 await fs.writeFile(path.join(build,`draft-${i+1}.png`),new Uint8Array(await png.arrayBuffer()));
 const layout=await p.slides.items[i].export({format:'layout'});
 await fs.writeFile(path.join(build,`slide-${i+1}.layout.json`),await layout.text());
}
if(process.env.FINALIZE==='1') {
 const final=path.join(out,process.env.OUTPUT_NAME||'follow_lift_mpc_twinning_diagram.pptx');
 const result=await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath:final,
  pythonExecutable:python,
  integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','15240000,8572500','--validate-heading-fit'],
  fontPolicy:{basis:'reference',families:[font],referencePath:validationReference,referenceSha256},verifyArtifactToolImport:true,
  receiptPath:path.join(build,path.basename(final)+'.validation.json')});
 const finalDeck=await PresentationFile.importPptx(await FileBlob.load(final));
 for(let i=0;i<finalDeck.slides.items.length;i++) {
  const png=await finalDeck.export({slide:finalDeck.slides.items[i],format:'png',scale:1});
  await fs.writeFile(path.join(build,`final-${i+1}.png`),new Uint8Array(await png.arrayBuffer()));
 }
 console.log(JSON.stringify({final,font,result}));
} else console.log(JSON.stringify({candidate,font,slides:p.slides.items.length}));
