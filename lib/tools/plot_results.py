
import csv
import matplotlib.pyplot as plt
import os
import paramiko


ssh_client = paramiko.SSHClient()
with paramiko.SSHClient() as ssh_client:
    ssh_client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh_client.connect('192.168.55.1', username='ari', password='')

#     (stdin, stdout, stderr) = ssh_client.exec_command('pwd')
#     output = stdout.read()
#     print(str(output, 'utf8'))

#     (stdin, stdout, stderr) = ssh_client.exec_command('ls')
#     output = stdout.read()
#     print(str(output, 'utf8'))

#     (stdin, stdout, stderr) = ssh_client.exec_command('cd dev')
#     output = stdout.read()
#     print(str(output, 'utf8'))

#     (stdin, stdout, stderr) = ssh_client.exec_command('pwd')
#     output = stdout.read()
#     print(str(output, 'utf8'))

# exit()
    with ssh_client.open_sftp() as sftp_client:
    # sftp_client = ssh_client.open_sftp()
        remote_file = sftp_client.open('/home/ari/dev/IACLIB/build/timings.csv')
        file_contents = remote_file.read()
        print(file_contents)

        # for line in remote_file:
        #     print(line)

# try:
#     for line in remote_file:
#         # process line
# # finally:
#     remote_file.close()
#     sftp.close()

remote_file.close()
sftp_client.close()





exit()


with open('./build/timings.csv', newline='') as file:
    csvreader = csv.reader(file)
    firstLine = next(csvreader)
    data = list(csvreader)

print()
print(firstLine)
print()
# print(data)
# print()

table = [[float(j) for j in i] for i in data]
print(table)

# Tracer le graphique
# plt.imshow(table)
# plt.colorbar()

fig, ax = plt.subplots()
ax.plot(table, linewidth=2.0)
# ax.set(xlim=(0, 8), xticks=np.arange(1, 8),
#        ylim=(0, 8), yticks=np.arange(1, 8))

plt.show()
plt.show()


















exit()



with open('./build/timings.csv', newline='') as file:
    csvreader = csv.reader(file)
    firstLine = next(csvreader)
    data = list(csvreader)

print()
print(firstLine)
print()
# print(data)
# print()

table = [[float(j) for j in i] for i in data]
print(table)

# Tracer le graphique
# plt.imshow(table)
# plt.colorbar()

fig, ax = plt.subplots()
ax.plot(table, linewidth=2.0)
# ax.set(xlim=(0, 8), xticks=np.arange(1, 8),
#        ylim=(0, 8), yticks=np.arange(1, 8))

plt.show()
