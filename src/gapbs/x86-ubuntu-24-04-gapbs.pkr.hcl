packer {
  required_plugins {
    qemu = {
      source  = "github.com/hashicorp/qemu"
      version = "~> 1"
    }
  }
}

variable "image_name" {
  type    = string
  default = "x86-ubuntu-24-04-gapbs"
}

variable "ssh_password" {
  type    = string
  default = "12345"
}

variable "ssh_username" {
  type    = string
  default = "gem5"
}

variable "ubuntu_version" {
  type    = string
  default = "24.04"
  validation {
    condition     = contains(["24.04", "26.04"], var.ubuntu_version)
    error_message = "Ubuntu version must be either 24.04 or 26.04."
  }
}

locals {
  disk_image_data = {
    "24.04" = {
      disk_image_file     = "./x86-ubuntu-24.04-20250515"
      iso_checksum        = "sha256:58dfdabfd2510657776ad946c8c4e9cceacbd0806414690598a4f4808c2349b6"
      output_dir          = "disk-image-gapbs-ubuntu-24-04"
      disk_size           = "5800"
      netplan_restore_cmd = "mv /etc/netplan/50-cloud-init.yaml.bak /etc/netplan/50-cloud-init.yaml"
    }
    "26.04" = {
      # TODO: Point this at the published x86 26.04 base image once it is
      # uploaded to gem5 resources.
      disk_image_file     = "../ubuntu-generic-diskimages/x86-disk-image-26-04/x86-ubuntu"
      iso_checksum        = "sha256:bdbbf1314d40a530529067449b50e1fd8b263435549662eb0c08b65112a8c9c7"
      output_dir          = "disk-image-gapbs-ubuntu-26-04"
      # The build grows the root partition to fill the disk. The 26.04 base
      # image is fuller than 24.04, so this needs more room; it leaves about
      # 390 MB free after the build (the LiveJournal step briefly needs ~260 MB
      # more).
      disk_size           = "6800"
      netplan_restore_cmd = "mv /etc/netplan/00-installer-config.yaml.bak /etc/netplan/00-installer-config.yaml"
    }
  }
}

source "qemu" "initialize" {
  accelerator      = "kvm"
  # login discards anything typed before its password prompt is ready, which
  # can take seconds when the host's disk is busy. So wait after the user
  # name and type the password twice: if the first one was discarded the
  # second logs in, otherwise the shell just reports "12345: command not
  # found". sudo -S reads its password from the pipe, so it has no prompt
  # that could discard typed input.
  boot_command     = ["<wait120>",
                      "gem5<enter><wait10>",
                      "12345<enter><wait10>",
                      "12345<enter><wait10>",
                      "echo 12345 | sudo -S sh -c '${local.disk_image_data[var.ubuntu_version].netplan_restore_cmd} && netplan apply'<enter><wait10>",
                      "<wait>"]
  cpus             = "4"
  disk_size        = local.disk_image_data[var.ubuntu_version].disk_size
  format           = "raw"
  headless         = "true"
  disk_image       = "true"
  iso_checksum     = local.disk_image_data[var.ubuntu_version].iso_checksum
  iso_urls         = [local.disk_image_data[var.ubuntu_version].disk_image_file]
  memory           = "8192"
  output_directory = local.disk_image_data[var.ubuntu_version].output_dir
  qemu_binary      = "/usr/bin/qemu-system-x86_64"
  qemuargs         = [["-cpu", "host"], ["-display", "none"]]
  shutdown_command = "echo '${var.ssh_password}'|sudo -S shutdown -P now"
  ssh_password     = "${var.ssh_password}"
  ssh_username     = "${var.ssh_username}"
  ssh_wait_timeout = "60m"
  vm_name          = "${var.image_name}"
  ssh_handshake_attempts = "1000"
}

build {
  sources = ["source.qemu.initialize"]
  provisioner "file" {
    destination = "/home/gem5/"
    source      = "gapbs-with-roi-annotations/gapbs"
  }
  provisioner "shell" {
    execute_command = "echo '${var.ssh_password}' | {{ .Vars }} sudo --preserve-env=UBUNTU_VERSION -S bash '{{ .Path }}'"
    scripts         = ["scripts/post-installation.sh"]
    environment_vars = ["UBUNTU_VERSION=${var.ubuntu_version}"]
    expect_disconnect = true
  }
}