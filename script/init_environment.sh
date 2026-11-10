rm -r OCR-*
rm mets.xml
rm -r output/
rm *.log

docker run --rm -u "$(id -u)" -v "$PWD:/data" -w /data ocrd/all:maximum ocrd-import --nonnum-ids --ignore /data
