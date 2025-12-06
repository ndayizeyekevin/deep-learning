<?php
$response = null;
$outputLines = [];

if ($_SERVER['REQUEST_METHOD'] == 'POST' && isset($_FILES['prescription_image'])) {
    $upload_dir = 'uploads/';
    if (!is_dir($upload_dir)) mkdir($upload_dir, 0777, true);

    $file_path = $upload_dir . basename($_FILES['prescription_image']['name']);
    
    if (move_uploaded_file($_FILES['prescription_image']['tmp_name'], $file_path)) {
        // First try to call the local FastAPI prediction server
        $server_url = 'http://127.0.0.1:8000/predict';
        $ch = curl_init();
        $cfile = curl_file_create($file_path);
        $data = array('file' => $cfile);
        curl_setopt($ch, CURLOPT_URL, $server_url);
        curl_setopt($ch, CURLOPT_POST, true);
        curl_setopt($ch, CURLOPT_POSTFIELDS, $data);
        curl_setopt($ch, CURLOPT_RETURNTRANSFER, true);
        curl_setopt($ch, CURLOPT_CONNECTTIMEOUT, 2);
        curl_setopt($ch, CURLOPT_TIMEOUT, 10);
        $resp = curl_exec($ch);
        $curl_err = curl_error($ch);
        curl_close($ch);

        $decoded = null;
        if ($resp !== false) {
            $decoded = json_decode($resp, true);
        }

        if (is_array($decoded) && isset($decoded['label'])) {
            $lbl = strtoupper($decoded['label']);
            if ($lbl === 'GOOD' || $lbl === 'BAD') {
                $response = $lbl;
            } else {
                $response = 'ERROR';
                $outputLines = array($resp);
            }
        } else {
            // Fallback: if server not available, call the local script (legacy)
            $python = 'python'; // change if needed: full path to python.exe
            $script = __DIR__ . DIRECTORY_SEPARATOR . 'predict.py';
            $fileArg = escapeshellarg($file_path);
            $cmd = escapeshellcmd($python) . ' ' . escapeshellarg($script) . ' ' . $fileArg . ' 2>&1';
            exec($cmd, $outputLines);
            $last = trim(end($outputLines));
            if ($last === "GOOD") $response = "GOOD";
            elseif ($last === "BAD") $response = "BAD";
            else $response = "ERROR";
        }
    } else {
        $response = "UPLOAD_FAIL";
    }
}
?>

<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Prescription Image Quality Check</title>

<!-- Google Fonts + Sweetalert -->
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap">
<script src="https://cdn.jsdelivr.net/npm/sweetalert2@11"></script>

<style>
    body{
        font-family: 'Poppins', sans-serif;
        background:#f4f6f9;
        display:flex;
        justify-content:center;
        align-items:center;
        height:100vh;
        margin:0;
    }
    .container{
        background:white;
        width:420px;
        padding:30px;
        text-align:center;
        border-radius:15px;
        box-shadow:0px 4px 15px rgba(0,0,0,.1);
    }
    h1{font-weight:600;margin-bottom:20px;}
    input[type=file]{
        background:#eef1f5;
        padding:12px;
        width:100%;
        border-radius:6px;
        border:1px solid #d7d9dd;
        margin-bottom:15px;
    }
    button{
        background:#0066ff;
        border:0;
        padding:12px 25px;
        font-size:16px;
        color:#fff;
        border-radius:6px;
        cursor:pointer;
        transition:.3s;
    }
    button:hover{background:#004ecc;}

    img.preview{
        width:100%;
        display:none;
        margin-top:10px;
        border-radius:8px;
        box-shadow:0px 2px 8px rgba(0,0,0,.15);
    }
</style>

</head>
<body>

<div class="container">
    <h1>Prescription Quality Check</h1>
    
    <form method="post" enctype="multipart/form-data">
        <input type="file" id="imgInput" name="prescription_image" accept="image/*" required>
        <img id="preview" class="preview">
        <button type="submit">Analyze Image</button>
    </form>
</div>

<script>
// IMAGE PREVIEW
document.getElementById('imgInput').onchange = evt => {
    const [file] = evt.target.files;
    if(file){
        preview.src = URL.createObjectURL(file);
        preview.style.display = "block";
    }
};

// SWEETALERT RESPONSE AFTER PREDICTION
<?php if($response): ?>

    <?php if($response === "GOOD"): ?>
        Swal.fire({
            title:"GOOD QUALITY 📄",
            text:"Image is clear and readable — proceed!",
            icon:"success",
            confirmButtonColor:"#007bff"
        })

    <?php elseif($response === "BAD"): ?>
        Swal.fire({
            title:"BAD IMAGE ⚠",
            text:"Image is not readable. Please upload a clearer one.",
            icon:"warning"
        })

    <?php elseif($response === "UPLOAD_FAIL"): ?>
        Swal.fire({
            title:"Upload Error ❌",
            text:"File could not be uploaded.",
            icon:"error"
        })

    <?php else: ?>
        Swal.fire({
            title:"Prediction Failed ❗",
            html:`Unexpected Output:<br><pre><?= implode("\n", $outputLines) ?></pre>`,
            icon:"error"
        })

    <?php endif; ?>

<?php endif; ?>
</script>

</body>
</html>
