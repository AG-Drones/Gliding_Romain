import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { Presentation, PresentationFile, FileBlob } from '@oai/artifact-tool';

const root = 'C:/Users/poletti/OneDrive - vki.ac.be/Documents/ChatGPT/Gliding';
const build = path.join(root, 'tmp/controller_diagram_build');
const out = path.join(root, 'NOTES/controller_diagram');
const skill = 'C:/Users/poletti/.codex/plugins/cache/openai-primary-runtime/presentations/26.909.12148/skills/presentations';
const python = 'C:/Users/poletti/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe';
const { resolvePresentationFont, finalizePresentation } = await import(pathToFileURL(path.join(skill, 'container_tools/artifact_tool_utils.mjs')));
const font = resolvePresentationFont();
const p = Presentation.create({slideSize: {width:1600,height:900}});
const C = {ink:'#152C3E', muted:'#536574', control:'#195FA2', cf:'#EDF5FC', plant:'#157866', pf:'#EDF7F3', twin:'#70589A', tf:'#F3F0F8', disturbance:'#AD642A', line:'#536574'};
let seq=0;
function text(s,t,x,y,w,h,size=25,color=C.ink,bold=false,align='left') {
  const a=s.shapes.add({geometry:'textbox',name:`text-${++seq}`,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
  a.text=t;
  a.text.style={typeface:font,fontSize:size,color,bold,alignment:align,verticalAlignment:'middle',autoFit:'none',insets:{left:0,right:0,top:0,bottom:0}};
  return a;
}
function box(s,title,body,x,y,w,h,color=C.control,fill=C.cf) {
  const a=s.shapes.add({geometry:'rect',name:title,position:{left:x,top:y,width:w,height:h},fill,line:{fill:color,width:2}});
  text(s,title,x+16,y+14,w-32,40,28,color,true,'center');
  if(body)text(s,body,x+16,y+60,w-32,h-70,23,C.ink,false,'center');
  return a;
}
function point(s,x,y) {
  return s.shapes.add({geometry:'rect',name:`anchor-${++seq}`,position:{left:x-.1,top:y-.1,width:.2,height:.2},fill:'none',line:{fill:'none',width:0}});
}
function route(s,pts,{color=C.line,dashed=false,arrow=true}={}) {
  const nodes=pts.map(([x,y])=>point(s,x,y));
  for(let i=1;i<nodes.length;i++)s.shapes.connect(nodes[i-1],nodes[i],{kind:'straight',line:{fill:color,width:2.4,style:dashed?'dashed':'solid'},...(arrow&&i===nodes.length-1?{tail:{type:'triangle',width:'med',length:'med'}}:{})});
}
function label(s,t,x,y,w,color=C.line,size=22) {text(s,t,x,y,w,32,size,color,false,'center');}
function slide(title,subtitle) {
  const s=p.slides.add();s.background.fill='#FFFFFF';
  text(s,title,48,35,1495,65,46,C.ink,true);
  text(s,subtitle,50,111,1490,62,25,C.muted);
  return s;
}
function notes(s,body,files) {s.speakerNotes.textFrame.setText(body+'\n\nLocal sources:\n'+files.map(f=>path.join(root,f)).join('\n'));}

// 1. Closed-loop architecture. Each block and signal is an editable PPT object.
{
 const s=slide('MPC and force-tracking architecture','Current gliding simulation, with the wing plant prepared for replacement by the testbench');
 box(s,'Course','Target\nObstacles',40,280,170,150,C.line,'#F6F8FA');
 box(s,'Lift MPC','Flight model + polar\nPredicts L_ref, D_ref',270,280,260,150);
 box(s,'Force PI','Inverse polar + PI\nLift-error correction',610,280,240,150);
 box(s,'Inner LQR','Wing-state feedback\nMotor pulses',930,280,230,150);
 box(s,'Wing plant','Motor + flexible wing\nAerodynamic forces',1250,280,300,150,C.plant,C.pf);
 route(s,[[210,355],[270,355]]);
 route(s,[[530,355],[610,355]],{color:C.control}); label(s,'L_ref',531,316,78,C.control);
 route(s,[[850,355],[930,355]],{color:C.control}); label(s,'θ_ref',851,316,78,C.control);
 route(s,[[1160,355],[1250,355]],{color:C.control}); label(s,'Pulses',1162,316,85,C.control);
 text(s,'Two-stage force controller',628,221,510,35,27,C.control,true,'center');
 text(s,'MPC update: 0.05 s',270,234,270,35,22,C.muted);
 text(s,'Controller / plant step: 0.005 s',629,248,522,28,21,C.muted,false,'center');
 text(s,'Fixed fan duty + wind gusts',1230,196,325,35,24,C.disturbance,false,'center');
 route(s,[[1400,237],[1400,280]],{color:C.disturbance});
 route(s,[[1340,430],[1340,527],[1045,527],[1045,430]],{color:C.plant});
 label(s,'Wing angle and rate',1058,488,280,C.plant);
 route(s,[[1405,430],[1405,592],[730,592],[730,430]],{color:C.plant});
 label(s,'Measured lift L_meas',755,551,425,C.plant);
 box(s,'Virtual flight dynamics','Integrates achieved lift and drag\ns = [x, h, v_x, v_h]',1030,670,440,135,C.twin,C.tf);
 route(s,[[1550,380],[1575,380],[1575,738],[1470,738]],{color:C.plant});
 text(s,'L, D\n+ wind',1482,626,88,70,22,C.plant,false,'center');
 route(s,[[1030,738],[400,738],[400,430]],{color:C.twin});
 label(s,'Current virtual flight state s',497,696,470,C.twin);
 text(s,'MPC predicts nominal airflow. Gusts act on the wing forces and virtual flight; drone velocity does not command the fan.',50,838,1500,40,23,C.muted);
 notes(s,'The online signal path follows gliding_mpc_lift_simulation.run_simulation and LQRForceTracker.step. The force loop is PI plus nominal inverse-polar feedforward; only the inner mechanical controller is LQR. D_ref accompanies the polar-compatible MPC plan but is not independently commanded. MPC also receives previous achieved lift for its smoothness term (omitted from the overview). The virtual drone integrates achieved forces, while the solver predicts with zero wind and ideal lift tracking. Mechanical motor angle is estimated from issued pulses. Current LQR launcher timing is 0.05 s for MPC and 0.005 s for plant/force tracking. Simulation forces come from the polar; testbench integration is intended rather than active hardware in this launcher. Sensor and physical force noise should be distinguished.', ['CODE/SIMULATION/gliding_mpc_lift_simulation.py','CODE/SIMULATION/lift_lqr.py','CODE/SIMULATION/gliding_mpc_lib/mpc_lift.py','CODE/SIMULATION/gliding_mpc_lib/drone_dynamics.py','CODE/SIMULATION/run_gliding_mpc_lift_lqr.py']);
}

// 2. Details of the two stages, preserving the actual controller architecture.
{
 const s=slide('The two stages of force tracking','An outer force PI sets the pitch reference; the inner LQR drives the motor');
 box(s,'Reference','L_ref',45,356,170,130,C.line,'#F6F8FA');
 box(s,'Force PI','e = (L_ref − L_meas) / L_scale\nΔθ = Kp e + Ki ∫e dt',390,350,355,160);
 box(s,'Feedforward polar','θ_ff = inverse polar(L_ref)\nNominal fan duty',390,177,355,120);
 const sum=s.shapes.add({geometry:'ellipse',name:'sum pitch terms',position:{left:835,top:394,width:62,height:62},fill:'#FFFFFF',line:{fill:C.control,width:2}});
 text(s,'+',835,400,62,43,34,C.control,true,'center');
 box(s,'Mechanical LQR','u = −K z\nNormalized wing-state error',1010,350,280,160);
 box(s,'Pulse limits','Rounding\nMotor travel limits',1365,350,190,160);
 route(s,[[215,421],[390,421]],{color:C.control});
 route(s,[[290,421],[290,237],[390,237]],{color:C.control});
 route(s,[[745,237],[866,237],[866,394]],{color:C.control}); label(s,'θ_ff',762,201,99,C.control);
 route(s,[[745,425],[835,425]],{color:C.control});label(s,'Δθ',748,384,78,C.control);
 route(s,[[897,425],[1010,425]],{color:C.control});label(s,'θ_ref',904,384,100,C.control);
 route(s,[[1290,425],[1365,425]],{color:C.control});label(s,'u',1292,384,70,C.control);
 box(s,'Wing plant','Motor, wing dynamics and airflow\nLift and wing-state measurements',1050,665,505,132,C.plant,C.pf);
 route(s,[[1460,510],[1460,665]],{color:C.control});label(s,'Applied pulses',1235,588,200,C.control);
 route(s,[[1125,665],[1125,555],[1150,555],[1150,510]],{color:C.plant});
 text(s,'θ, θ̇, θ_motor estimate',698,579,402,38,23,C.plant,false,'center');
 route(s,[[1050,731],[550,731],[550,510]],{color:C.plant});label(s,'L_meas',670,690,180,C.plant);
 text(s,'Trim saturation and anti-windup\nact in the force PI stage.',65,551,385,95,24,C.muted,false,'center');
 text(s,'The LQR uses angle, angular rate and motor-angle error relative to θ_ref. Wind enters through the measured force.',50,838,1495,40,23,C.muted);
 notes(s,'The implementation defines normalized_error=(lift_g-reference_g)/LIFT_ERROR_SCALE_G and subtracts Kp*normalized_error and Ki*integral_error from the nominal trim. This slide uses the equivalent convention e=(reference-measurement)/scale and adds PI correction. Feedforward uses aerodynamic_trim at nominal fan duty. commanded_trim is saturated to motor angle limits. Conditional integration provides anti-windup. z=[(theta-theta_ref)/scale0, rate/scale1, (estimated motor angle-theta_ref)/scale2]. The applied command is rounded, pulse-limited, and limited by motor/wing angles. Motor angle estimate integrates issued pulses. Force conversion: MPC interface is newtons; the reused force controller uses gram-force. The feedback and final plant force evaluations use the pre- and post-actuation wing state respectively.', ['CODE/SIMULATION/run_gust_rejection.py','CODE/SIMULATION/lift_lqr.py']);
}

// 3. Model roles in the implemented gliding architecture.
{
 const s=slide('Models used by the controller and plant','The prediction uses nominal models; the simulated plant receives the actual wind');
 box(s,'Aerodynamic polar','L, D = polar(duty, θ)',60,218,345,155,C.twin,C.tf);
 box(s,'MPC + force feedforward','Nominal lift / drag relation\nInverse polar gives pitch',560,218,440,155);
 box(s,'Simulated aerodynamics','Polar at actual wing angle\nGust changes effective duty',1120,218,425,155,C.plant,C.pf);
 route(s,[[405,271],[560,271]],{color:C.twin,dashed:true});
 route(s,[[405,334],[475,334],[475,408],[1090,408],[1090,296],[1120,296]],{color:C.twin,dashed:true});
 box(s,'Flight dynamics','s = [x, h, v_x, v_h]\nForces, mass and gravity',60,462,345,155,C.twin,C.tf);
 box(s,'MPC prediction','Ideal tracking of L_ref\nZero-wind force direction',560,462,440,155);
 box(s,'Virtual drone motion','Achieved lift and drag\nActual wind sets direction',1120,462,425,155,C.plant,C.pf);
 route(s,[[405,515],[560,515]],{color:C.twin,dashed:true});
 route(s,[[405,579],[475,579],[475,653],[1090,653],[1090,540],[1120,540]],{color:C.twin,dashed:true});
 box(s,'Wing + motor model','Pitch and motor dynamics',60,712,345,128,C.twin,C.tf);
 box(s,'LQR gain design','Linear wing model sets K',560,712,440,128);
 box(s,'Simulated wing plant','Motor pulses advance θ, θ̇',1120,712,425,128,C.plant,C.pf);
 route(s,[[405,752],[560,752]],{color:C.twin,dashed:true});
 route(s,[[405,815],[475,815],[475,870],[1090,870],[1090,776],[1120,776]],{color:C.twin,dashed:true});
 notes(s,'Dashed links denote use of a model, not online measurements or control signals. GlidingLiftMPC uses the nominal polar branch to map virtual lift to drag and equivalent angle. The outer force controller uses inverse nominal lift polar for feedforward. The simulated plant evaluates the aerodynamic polar at the actual wing angle and gust-dependent equivalent fan duty. The same point-mass flight dynamics are evaluated with nominal zero wind inside solve, and with actual wind and achieved forces for the virtual drone. The wing mechanical model is used for offline LQR gain design and to propagate the simulated wing; it is absent from the lift-MPC prediction. In a testbench deployment hardware and measured forces replace the simulated wing and polar plant evaluations. Fan-array calibration maps duty to airflow; actual gust effects remain external to the MPC prediction.', ['CODE/SIMULATION/gliding_mpc_lib/aerodynamics.py','CODE/SIMULATION/gliding_mpc_lib/drone_dynamics.py','CODE/SIMULATION/gliding_mpc_lib/mpc_lift.py','CODE/SIMULATION/lift_lqr.py','CODE/SIMULATION/run_gust_rejection.py']);
}

await fs.mkdir(out,{recursive:true});
const candidate=path.join(build,'candidate.pptx');
await(await PresentationFile.exportPptx(p)).save(candidate);
for(let i=0;i<p.slides.items.length;i++){
 const png=await p.export({slide:p.slides.items[i],format:'png',scale:1});
 await fs.writeFile(path.join(build,`draft-${i+1}.png`),new Uint8Array(await png.arrayBuffer()));
}
const final=path.join(out,process.env.OUTPUT_NAME||'controller_block_diagram.pptx');
const result=await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath:final,
 pythonExecutable:python,
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','15240000,8572500','--validate-heading-fit'],
 fontPolicy:{basis:'design',families:[font]},verifyArtifactToolImport:true,
 receiptPath:path.join(build,path.basename(final)+'.validation.json'),explicitTotalSlideCount:3});
const finalDeck=await PresentationFile.importPptx(await FileBlob.load(final));
for(let i=0;i<finalDeck.slides.items.length;i++){
 const png=await finalDeck.export({slide:finalDeck.slides.items[i],format:'png',scale:1});
 await fs.writeFile(path.join(build,`final-${i+1}.png`),new Uint8Array(await png.arrayBuffer()));
}
console.log(JSON.stringify({final,font,result}));
