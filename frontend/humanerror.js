
let chart;

function calculateResult(){

let form = document.getElementById("quizForm");
let answers = new FormData(form);

let correct = 0;

for (let value of answers.values()) {
if(value === "correct"){
correct++;
}
}

let percentage = (correct/6)*100;

showChart(percentage);
showMessage(percentage);

}

function showChart(score){

let ctx = document.getElementById("resultChart").getContext("2d");

if(chart){
chart.destroy();
}

chart = new Chart(ctx, {

type:'doughnut',

data:{
datasets:[{
data:[score,100-score],
backgroundColor:["#4CAF50","#e85555"],
borderWidth:0
}]
},

options:{
circumference:180,
rotation:270,
cutout:'70%',
plugins:{
legend:{display:false}
}
}

});

}

function showMessage(score){

let message = document.getElementById("resultMessage");

if(score <= 30){
message.innerText = "You are an easy target for getting hacked.";
message.style.color = "red";
}

else if(score <= 60){
message.innerText = "Improvement is needed.";
message.style.color = "orange";
}

else{
message.innerText = "Congratulations! You wont get hacked very easily.";
message.style.color = "green";
}

}