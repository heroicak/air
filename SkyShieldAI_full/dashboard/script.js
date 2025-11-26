async function getPrediction(){
  const now = new Date();
  const payload = {
    hour: now.getHours(),
    dayofweek: now.getDay(),
    month: now.getMonth()+1,
    pm25_3h_mean: 40,
    pm25_6h_mean: 45,
    pm25_24h_mean: 55
  };
  const res = await fetch('/api/predict', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify(payload)
  });
  const data = await res.json();
  document.getElementById('output').innerHTML = '<pre>' + JSON.stringify(data, null, 2) + '</pre>';
}

document.getElementById('predictBtn').addEventListener('click', getPrediction);
