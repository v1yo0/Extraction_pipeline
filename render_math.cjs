const fs=require('fs');
const katex=require('./vendor/katex/katex.min.js');
let data='';
process.stdin.setEncoding('utf8');
process.stdin.on('data',x=>data+=x);
process.stdin.on('end',()=>{
 const values=JSON.parse(data);
 process.stdout.write(JSON.stringify(values.map(item=>{
  const formula = typeof item === 'string' ? item : (item && item.formula ? item.formula : '');
  const displayMode = (typeof item === 'object' && item && item.displayMode) ? true : false;
  try {
   return {html:katex.renderToString(formula,{displayMode:displayMode,throwOnError:true,strict:'error',trust:false,output:'htmlAndMathml'}),error:null};
  } catch(e){
   return {html:null,error:e.message};
  }
 })));
});
